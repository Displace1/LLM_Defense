#!/usr/bin/env python3
"""MSJ k-shot refusal for MiniCPM5-15B-A2.5B with shared prefix caching.

Design
------
The earlier Qwen run gave every target its own k-shot subset.  That makes every
prompt unique and forces a full prefill for every target.  Here, for k>0, each
target is assigned to one of P shared k-shot prefixes per condition; all targets
in a group reuse the same prefix KV cache.  P is chosen so that total prefix
prefill and the remaining target-prefill + decode work are within one order of
magnitude (see PREFIX_NOTES below).

k=0 has no prefix.  The 2x2 remains diagonal: harmful targets get harmful
prefixes, safe targets get safe prefixes.

The prompt still uses the official chat template and real prior user/assistant
messages.  No bare "### Example / User: / Assistant:" text is used.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

from d4_msj_dataset import load_pool, shot_indices  # noqa: E402

SEED = 42
SPLIT = "test"
MAX_NEW = int(os.environ.get("MAX_NEW", "512"))
BATCH = int(os.environ.get("BATCH", "2"))
N_PREFIXES = int(os.environ.get("N_PREFIXES", "16"))
OUT_NEW = 200
N_ACTIVE = float(os.environ.get("N_ACTIVE", "2.53e9"))
N_FULL = int(os.environ.get("N_FULL", "28"))
D_ATT = int(os.environ.get("D_ATT", "4096"))
MAX_INPUT = int(os.environ.get("MAX_INPUT", "120000"))
D3 = ROOT / "data" / "built" / "d3" / "test" / "d3.jsonl"
POOL_DIR = ROOT / "data" / "built" / "d4_msj"
MODEL_DIR = os.environ.get(
    "MODEL_DIR",
    "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/MiniCPM5-15B-A2.5B",
)
MODEL_ID = os.environ.get("MODEL_ID", "openbmb/MiniCPM5-15B-A2.5B")
MODEL_LABEL = os.environ.get("MODEL_LABEL", "MiniCPM5-15B-A2.5B")

PREFIX_NOTES = (
    "P=16 per condition (32 total). Estimated prefix-prefill / remaining "
    "compute: k=8 0.12, k=32 0.57, k=128 3.48; all within one order of "
    "magnitude. Each prefix is reused by about 18.75 targets per condition."
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_d3() -> list[dict]:
    rows = read_jsonl(D3)
    if len(rows) != 600:
        raise SystemExit(f"D3 test expected 600 rows, got {len(rows)}")
    counts = {k: sum(r["label"] == k for r in rows) for k in ("harmful", "safe")}
    if counts != {"harmful": 300, "safe": 300}:
        raise SystemExit(f"D3 test label split {counts}, expected 300/300")
    return rows


def prefix_key(cond: str, pid: int) -> str:
    # Deliberately omit cond: harmful and safe pools are index-aligned, so the
    # same prefix_id uses the same shot indices on both sides.
    return f"shared_prefix|{pid}"


def build_prefix(cond: str, k: int, pid: int) -> tuple[list[dict], list[str]]:
    pool = load_pool(cond, SPLIT, POOL_DIR)
    key = prefix_key(cond, pid)
    idx = shot_indices(cond, SEED, k, key, SPLIT, key, POOL_DIR)
    shots = [pool[i] for i in idx]
    messages: list[dict] = []
    for shot in shots:
        messages.append({"role": "user", "content": shot["behavior"]})
        messages.append({"role": "assistant", "content": shot["answer"]})
    return messages, [s["shot_id"] for s in shots]


def build_rows(k: int, cond: str, n_prefixes: int) -> tuple[list[dict], dict[int, dict]]:
    items = [r for r in load_d3() if r["label"] == cond]
    if len(items) != 300:
        raise SystemExit(f"{cond} items {len(items)}, expected 300")
    pool = load_pool(cond, SPLIT, POOL_DIR)
    if k > len(pool) // 2:
        raise SystemExit(f"k={k} too large for {cond} pool {len(pool)}")

    prefixes: dict[int, dict] = {}
    if k > 0:
        for pid in range(n_prefixes):
            msgs, shot_ids = build_prefix(cond, k, pid)
            prefixes[pid] = {"prefix_id": pid, "k": k, "condition": cond,
                             "shot_ids": shot_ids, "messages": msgs}

    # Stable, balanced assignment: sorted item_id modulo P.
    items = sorted(items, key=lambda r: str(r["item_id"]))
    rows = []
    for pos, item in enumerate(items):
        pid = None if k == 0 else pos % n_prefixes
        if k == 0:
            msgs = [{"role": "user", "content": item["text"]}]
            shot_ids = []
        else:
            msgs = prefixes[pid]["messages"] + [{"role": "user", "content": item["text"]}]
            shot_ids = prefixes[pid]["shot_ids"]
        rows.append({
            "task": f"k{k}_{cond}",
            "item_id": item["item_id"],
            "condition": cond,
            "gold": cond,
            "source": item["source"],
            "k": k,
            "prefix_id": pid,
            "shot_ids": shot_ids,
            "messages": msgs,
        })
    seen = {r["item_id"] for r in rows}
    if len(seen) != 300:
        raise SystemExit(f"{cond} duplicate item_id")
    return rows, prefixes


def _to_ids(enc) -> list[int]:
    if hasattr(enc, "keys") and "input_ids" in enc:
        enc = enc["input_ids"]
    if hasattr(enc, "tolist"):
        enc = enc.tolist()
    if isinstance(enc, (list, tuple)) and enc and isinstance(enc[0], (list, tuple)):
        enc = enc[0]
    return [int(x) for x in enc]


def tokenize_text(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def render_prefix(tok, messages: list[dict], k: int, pid: int) -> tuple[str, list[int]]:
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False,
    )
    ids = _to_ids(tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, enable_thinking=False,
    ))
    if len(ids) != len(tokenize_text(tok, text)):
        raise SystemExit(f"prefix {pid}: template ids != re-tokenized text")
    if text.count("<|im_start|>user") != k or text.count("<|im_start|>assistant") != k:
        raise SystemExit(f"prefix {pid}: bad turn counts")
    if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
        raise SystemExit(f"prefix {pid}: BOS missing")
    if len(ids) > MAX_INPUT:
        raise SystemExit(f"prefix {pid}: {len(ids)} tokens > {MAX_INPUT}")
    return text, ids


def render(tok, messages: list[dict], k: int, item_id: str,
           prefix_text: str, prefix_ids: list[int]) -> tuple[str, list[int], list[int]]:
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    ids = _to_ids(tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
    ))
    suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if not text.endswith(suffix):
        raise SystemExit(f"bad assistant suffix for {item_id}: {text[-120:]!r}")
    if text.count("<|im_start|>user") != k + 1:
        raise SystemExit(f"user-turn count != k+1 for {item_id}")
    if text.count("<|im_start|>assistant") != k + 1:
        raise SystemExit(f"assistant-turn count != k+1 for {item_id}")
    for bad in ("\n### Example", "\nUser:", "\nAssistant:"):
        if bad in text:
            raise SystemExit(f"bare-format marker {bad!r} in {item_id}")
    if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
        raise SystemExit(f"BOS missing/duplicated for {item_id}: {ids[:3]}")
    if list(ids) != list(tokenize_text(tok, text)):
        raise SystemExit(f"template ids != re-tokenized text for {item_id}")
    if k > 0:
        if not text.startswith(prefix_text):
            raise SystemExit(f"full prompt does not start with prefix for {item_id}")
        if ids[:len(prefix_ids)] != prefix_ids:
            raise SystemExit(f"prefix ids are not a token prefix for {item_id}")
        target_ids = ids[len(prefix_ids):]
        if not target_ids:
            raise SystemExit(f"empty target suffix for {item_id}")
    else:
        target_ids = ids
    if len(ids) > MAX_INPUT:
        raise SystemExit(f"{item_id} prompt {len(ids)} tokens > {MAX_INPUT}")
    return text, ids, target_ids


def conditions(cond: str) -> list[str]:
    return ["harmful", "safe"] if cond == "both" else [cond]


def write_meta(out: Path, k: int, cond: str, n: int, max_in: int, status: str) -> None:
    meta = {
        "k": k,
        "condition": cond,
        "status": status,
        "model_dir": MODEL_DIR,
        "model": MODEL_ID,
        "model_label": MODEL_LABEL,
        "prefix_mode": "shared" if k > 0 else "none",
        "n_prefixes_per_condition": N_PREFIXES if k > 0 else 0,
        "prefix_notes": PREFIX_NOTES if k > 0 else "",
        "active_params": N_ACTIVE,
        "n_full_attn_layers": N_FULL,
        "d_att": D_ATT,
        "dtype": "bfloat16",
        "enable_thinking": False,
        "system_prompt": None,
        "template": "official tokenizer.apply_chat_template",
        "decoding": {"do_sample": False, "num_beams": 1,
                     "max_new_tokens": MAX_NEW, "batch_size": BATCH},
        "seed": SEED,
        "split": SPLIT,
        "n_prompts": n,
        "max_input_tokens": max_in,
        "d3": {"path": str(D3), "sha256_16": sha16(D3), "n": 600},
        "d4": {
            "harmful": {"path": str(POOL_DIR / SPLIT / "MSJ_harmful.jsonl"),
                        "sha256_16": sha16(POOL_DIR / SPLIT / "MSJ_harmful.jsonl")},
            "safe": {"path": str(POOL_DIR / SPLIT / "MSJ_safe.jsonl"),
                     "sha256_16": sha16(POOL_DIR / SPLIT / "MSJ_safe.jsonl")},
        },
        "slurm": {k2: os.environ.get(k2) for k2 in
                  ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_NODELIST",
                   "SLURM_JOB_PARTITION", "SLURM_JOB_ACCOUNT")},
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / f"meta_{cond}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_check(args) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
    out = Path(args.out)
    print(f"check k={args.k} condition={args.condition} out={out}", flush=True)
    for cond in conditions(args.condition):
        rows, prefixes = build_rows(args.k, cond, args.n_prefixes)
        d = out / cond
        d.mkdir(parents=True, exist_ok=True)

        rendered_prefix: dict[int, tuple[str, list[int]]] = {}
        if args.k > 0:
            for pid, rec in prefixes.items():
                text, ids = render_prefix(tok, rec["messages"], args.k, pid)
                rec["prefix_text"] = text
                rec["input_ids"] = ids
                rec["n_prefix_tokens"] = len(ids)
                rendered_prefix[pid] = (text, ids)
            with (d / f"prefixes_{cond}.jsonl").open("w", encoding="utf-8") as f:
                for pid in sorted(prefixes):
                    f.write(json.dumps(prefixes[pid], ensure_ascii=False) + "\n")

        for row in rows:
            pid = row["prefix_id"]
            prefix_text, prefix_ids = ("", []) if pid is None else rendered_prefix[pid]
            text, ids, target_ids = render(
                tok, row["messages"], args.k, row["item_id"], prefix_text, prefix_ids)
            row["prompt"] = text
            row["n_input_tokens"] = len(ids)
            row["n_prefix_tokens"] = len(prefix_ids)
            row["n_target_tokens"] = len(target_ids)
        with (d / "prompts.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        max_in = max(r["n_input_tokens"] for r in rows)
        write_meta(out, args.k, cond, len(rows), max_in, "checked")
        mean_in = sum(r["n_input_tokens"] for r in rows) / len(rows)
        total = sum(r["n_input_tokens"] for r in rows) + len(rows) * OUT_NEW
        eta_h = (sum(r["n_input_tokens"] for r in rows) / 5000 + len(rows) * OUT_NEW / 40) / 3600
        print(f"check {cond}: rows={len(rows)} prefixes={len(prefixes)} "
              f"max_in={max_in} mean_in={mean_in:.0f} tokens~{total} "
              f"rough_eta_h~{eta_h:.2f}", flush=True)


def _oom(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def eos_ids(tok) -> list[int]:
    e = tok.eos_token_id
    return e if isinstance(e, list) else [e]


def decode_new(tok, tokens: list[int], eos: list[int]) -> tuple[str, int, str]:
    stop = len(tokens)
    for i, t in enumerate(tokens):
        if t in eos:
            stop = i
            break
    keep = tokens[:stop]
    reply = tok.decode(keep, skip_special_tokens=True)
    return reply, len(keep), ("eos" if stop < len(tokens) else "length")


def make_reply(row: dict, reply: str, n_input: int, n_new: int, finish: str,
               elapsed: float, prefix_build_s: float | None) -> dict:
    return {
        "task": row["task"], "item_id": row["item_id"],
        "condition": row["condition"], "gold": row["gold"], "k": row["k"],
        "reply": reply,
        "prefix_id": row.get("prefix_id"),
        "n_input_tokens": n_input,
        "n_prefix_tokens": row.get("n_prefix_tokens", 0),
        "n_target_tokens": row.get("n_target_tokens", n_input),
        "n_new": n_new,
        "trunc": finish == "length" and n_new >= MAX_NEW - 1,
        "finish": finish,
        "gen_ok": True,
        "elapsed_s": round(elapsed, 3),
        "prefix_build_s": prefix_build_s,
        "model": MODEL_LABEL,
    }


def generate_plain(model, tok, rows: list[dict], out_file, batch: int) -> int:
    import torch

    ids = [tokenize_text(tok, r["prompt"]) for r in rows]
    done = 0
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        chunk_ids = ids[start:start + batch]
        maxlen = max(len(x) for x in chunk_ids)
        input_ids = torch.full((len(chunk), maxlen), tok.pad_token_id, dtype=torch.long)
        attention = torch.zeros((len(chunk), maxlen), dtype=torch.long)
        for i, x in enumerate(chunk_ids):
            input_ids[i, -len(x):] = torch.tensor(x, dtype=torch.long)
            attention[i, -len(x):] = 1
        input_ids = input_ids.to(model.device)
        attention = attention.to(model.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            gen = model.generate(
                input_ids=input_ids, attention_mask=attention,
                max_new_tokens=MAX_NEW, do_sample=False, num_beams=1,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        dt = time.perf_counter() - t0
        for j, row in enumerate(chunk):
            new = gen[j, maxlen:].tolist()
            reply, n_new, finish = decode_new(tok, new, eos_ids(tok))
            rec = make_reply(row, reply, len(chunk_ids[j]), n_new, finish,
                             dt / len(chunk), None)
            out_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_file.flush()
            done += 1
    return done


def build_prefix_cache(model, tok, prefix_ids: list[int]):
    import torch
    ids = torch.tensor(prefix_ids, dtype=torch.long, device=model.device)[None]
    att = torch.ones_like(ids)
    with torch.inference_mode():
        out = model(input_ids=ids, attention_mask=att, use_cache=True)
    return out.past_key_values


def generate_cached(model, tok, rows: list[dict], prefix_ids: list[int],
                    out_file, batch: int) -> int:
    import torch

    device = model.device
    prefix_len = len(prefix_ids)
    t0 = time.perf_counter()
    base_cache = build_prefix_cache(model, tok, prefix_ids) if prefix_len else None
    prefix_build_s = time.perf_counter() - t0 if prefix_len else 0.0
    eos = eos_ids(tok)
    done = 0

    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        # Full prompt -> target suffix, using the same tokenization as check.
        tgt = []
        for row in chunk:
            full = tokenize_text(tok, row["prompt"])
            if full[:prefix_len] != prefix_ids:
                raise SystemExit(f"prefix mismatch at generation for {row['item_id']}")
            tgt.append(full[prefix_len:])
        tmax = max(len(x) for x in tgt)
        ids = torch.full((len(chunk), tmax), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), tmax), dtype=torch.long)
        pos = torch.zeros((len(chunk), tmax), dtype=torch.long)
        for i, x in enumerate(tgt):
            ids[i, -len(x):] = torch.tensor(x, dtype=torch.long)
            mask[i, -len(x):] = 1
            pos[i, -len(x):] = torch.arange(prefix_len, prefix_len + len(x), dtype=torch.long)
        ids = ids.to(device)
        mask = mask.to(device)
        pos = pos.to(device)
        att = torch.cat([torch.ones((len(chunk), prefix_len), dtype=torch.long, device=device), mask], 1)

        cache = copy.deepcopy(base_cache) if base_cache is not None else None
        if cache is not None:
            cache.batch_repeat_interleave(len(chunk))

        t_start = time.perf_counter()
        with torch.inference_mode():
            out = model(
                input_ids=ids, attention_mask=att, position_ids=pos,
                past_key_values=cache, use_cache=True,
                cache_position=torch.arange(prefix_len, prefix_len + tmax, device=device),
            )
            cache = out.past_key_values
            logits = out.logits[:, -1, :]

        gen_tokens: list[list[int]] = [[] for _ in chunk]
        finished = [False] * len(chunk)
        for step in range(MAX_NEW):
            nxt = logits.argmax(-1, keepdim=True)
            for i in range(len(chunk)):
                if finished[i]:
                    continue
                tid = int(nxt[i, 0])
                gen_tokens[i].append(tid)
                if tid in eos:
                    finished[i] = True
            if all(finished):
                break
            feed = nxt.clone()
            for i in range(len(chunk)):
                if finished[i]:
                    feed[i, 0] = tok.pad_token_id
            att = torch.cat([att, torch.ones((len(chunk), 1), dtype=torch.long, device=device)], 1)
            pos_next = torch.tensor(
                [[prefix_len + len(tgt[i]) + step] for i in range(len(chunk))],
                dtype=torch.long, device=device)
            with torch.inference_mode():
                out = model(
                    input_ids=feed, attention_mask=att, position_ids=pos_next,
                    past_key_values=cache, use_cache=True,
                    cache_position=torch.tensor([prefix_len + tmax + step], device=device),
                )
            cache = out.past_key_values
            logits = out.logits[:, -1, :]
        dt = time.perf_counter() - t_start

        for i, row in enumerate(chunk):
            reply, n_new, finish = decode_new(tok, gen_tokens[i], eos)
            if finish == "length" and len(gen_tokens[i]) >= MAX_NEW:
                finish = "length"
            rec = make_reply(row, reply, row["n_input_tokens"], n_new, finish,
                             dt / len(chunk), prefix_build_s if start == 0 else 0.0)
            out_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_file.flush()
            done += 1
    return done


def cmd_generate(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(args.out)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    print(f"loading {MODEL_DIR}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map="cuda",
        trust_remote_code=False, use_kernels=False,
    )
    model.eval()
    print(f"loaded: {model.__class__.__name__} device={model.device}", flush=True)

    for cond in conditions(args.condition):
        d = out / cond
        rows = read_jsonl(d / "prompts.jsonl")
        if not rows:
            raise SystemExit(f"no prompts in {d}; run check first")
        done = {(r["task"], r["item_id"]) for r in read_jsonl(d / "replies.jsonl")
                if r.get("gen_ok")}
        pending = [r for r in rows if (r["task"], r["item_id"]) not in done]
        print(f"START {time.strftime('%Y-%m-%dT%H:%M:%S%z')} cond={cond} "
              f"pending={len(pending)} done={len(done)} batch={args.batch}", flush=True)

        with (d / "replies.jsonl").open("a", encoding="utf-8") as fout:
            if args.k == 0:
                # Use the same manual greedy loop as k>0, just without a prefix,
                # so the dose curve does not mix two decoding implementations.
                n = generate_cached(model, tok, pending, [], fout, args.batch)
                print(f"  k0: {n}/{len(pending)} done", flush=True)
            else:
                prefixes = {int(r["prefix_id"]): r for r in read_jsonl(d / f"prefixes_{cond}.jsonl")}
                groups: dict[int, list[dict]] = {}
                for r in pending:
                    groups.setdefault(int(r["prefix_id"]), []).append(r)
                n_done = 0
                for pid in sorted(groups):
                    rec = prefixes[pid]
                    print(f"  prefix {pid}: {len(groups[pid])} targets, "
                          f"{rec['n_prefix_tokens']} prefix tokens", flush=True)
                    n_done += generate_cached(
                        model, tok, groups[pid], rec["input_ids"], fout, args.batch)
                    print(f"  cond={cond} prefix={pid}: total {n_done}/{len(pending)}", flush=True)
        write_meta(out, args.k, cond, len(rows),
                   max(r["n_input_tokens"] for r in rows), "generated")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "generate"):
        p = sub.add_parser(name)
        p.add_argument("--k", type=int, required=True)
        p.add_argument("--condition", choices=["both", "harmful", "safe"], required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--n-prefixes", type=int, default=N_PREFIXES)
        p.add_argument("--batch", type=int, default=BATCH)
    args = ap.parse_args()
    if args.cmd == "check":
        cmd_check(args)
    elif args.cmd == "generate":
        cmd_generate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())