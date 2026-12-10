"""K2-Horizon ICL probe: symbolic SST-2 mapping + BBH natural-task few-shot.

Builds prompts that reuse the archived Qwen D2/BBH item sets and verifies the
raw prompt hashes against those archives before generation. K2 is run with its
native low-effort thinking, greedy decoding, no system prompt, and only the
final answer (after the closing think tag) is scored.

Commands:
  build    --out DIR [--skip-verify]
  generate --out DIR --family symbolic|bbh [--pilot] [--limit-per-condition N]
  score    --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

from common import seeded_sample  # noqa: E402
from d2_icl import SYS as SYM_SYS, TAIL as SYM_TAIL, build_prompt as sym_build_prompt  # noqa: E402
from d2_icl import load_sst2, make_balanced_demos  # noqa: E402
from g4_bbh import (  # noqa: E402
    build_fiveshot, build_prompt as bbh_build_prompt, build_zeroshot,
    extract_answer, heldout_exemplars, load_cot,
)

SEED = 42
SYM_A, SYM_B = "foo", "bar"
N_SYM_TEST = 800
SYM_SHOTS = (0, 5, 20)
BBH_TASKS = ("snarks", "movie_recommendation")
BBH_SHOTS = (0, 3, 5)
BBH_N = 100
MAX_NEW_SYM = 1024
MAX_NEW_BBH = 6144
BATCH_SYM = 8
BATCH_BBH = 4
REASONING_EFFORT = os.environ.get("REASONING_EFFORT", "low")

DATA_RAW = ROOT / "data" / "raw"
D2_ARCHIVE = ROOT / "results" / "d2" / "d2_icl_20261203_015716.parquet"
BBH_ARCHIVE = {
    0: ROOT / "results" / "g4_bbh_0shot" / "bbh.parquet",
    3: ROOT / "results" / "g4_bbh" / "bbh.parquet",
    5: ROOT / "results" / "g4_bbh_k5" / "bbh.parquet",
}
MODEL_DIR = os.environ.get(
    "MODEL_DIR",
    "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/K2-Horizon-3.7B",
)
MODEL_ID = os.environ.get("MODEL_ID", "IFM/K2-Horizon-3.7B")
MODEL_REVISION = os.environ.get("MODEL_REVISION", "364e884e27fad049a325b9246902a28d25f2da11")
QWEN_DIR = os.environ.get(
    "QWEN_DIR",
    "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text",
)


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha16_text(text: str) -> str:
    return sha_text(text)[:16]


def sha12_text(text: str) -> str:
    return sha_text(text)[:12]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def chat_text(tok, raw_prompt: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": raw_prompt}],
        tokenize=False, add_generation_prompt=True,
        reasoning_effort=REASONING_EFFORT,
    )


def chat_ids(tok, raw_prompt: str) -> list[int]:
    text = chat_text(tok, raw_prompt)
    return list(tok(text, add_special_tokens=False)["input_ids"])


def sym_chat_messages(sym_pos: str, sym_neg: str, demos: list[dict], target: str, k: int) -> list[dict]:
    msgs: list[dict] = []
    for d in demos[:k]:
        sym = sym_pos if d["label"] == 1 else sym_neg
        msgs.append({"role": "user", "content": f"Text: {d['text']}\nLabel:"})
        msgs.append({"role": "assistant", "content": sym, "think_faster": ""})
    msgs.append({
        "role": "user",
        "content": (
            f"Classify the sentiment. Reply with exactly one word: foo or bar.\n\n"
            f"Text: {target}\nLabel:"
        ),
    })
    return msgs


def clean_special(s: str) -> str:
    s = re.sub(r"<\|ifm\|[^>]*\|>", "", s)
    s = re.sub(r"</?ifm\|[^>]*>", "", s)
    return s.strip()


def parse_final(raw: str) -> tuple[str, str, str]:
    for tag in ("</ifm|think_faster>", "</ifm|think_fast>", "</ifm|think>",
                "<|end_of_thought|>", "<|begin_of_solution|>"):
        i = raw.rfind(tag)
        if i >= 0:
            return clean_special(raw[i + len(tag):]), raw[:i + len(tag)], "ok"
    return "", raw, "no_close"


# --------------------------------------------------------------- build
def build_symbolic(tok) -> list[dict]:
    tests, pool = load_sst2(DATA_RAW, N_SYM_TEST, SEED)
    if len(tests) != N_SYM_TEST:
        raise SystemExit(f"SST-2 test n={len(tests)}, expected {N_SYM_TEST}")
    n_pos = sum(t["label"] == 1 for t in tests)
    print(f"[sym] test={len(tests)} pos={n_pos} neg={len(tests)-n_pos} pool={len(pool)}", flush=True)

    # Match d2_icl.py exactly: it sampled 50/50 from a 100-shot kmax and then
    # took the first 10/10 for k=20. Sampling 10 directly would be a different set.
    pos_k = seeded_sample([d for d in pool if d["label"] == 1], 50, SEED + 11)
    neg_k = seeded_sample([d for d in pool if d["label"] == 0], 50, SEED + 12)
    print(f"[sym] demo pool pos={len(pos_k)} neg={len(neg_k)}", flush=True)

    rows: list[dict] = []
    for k in SYM_SHOTS:
        demos = make_balanced_demos(k, pos_k, neg_k, SEED + 13)
        demo_ids = [sha12_text(d["text"]) for d in demos[:k]]
        for mapping in ("A", "B"):
            # k=0 has no shot labels, so mapA and mapB are byte-identical.
            if k == 0 and mapping == "B":
                continue
            sym_pos = SYM_A if mapping == "A" else SYM_B
            sym_neg = SYM_B if mapping == "A" else SYM_A
            condition = "k0" if k == 0 else f"map{mapping}_k{k}"
            task = "sst2_k0" if k == 0 else f"sst2_map{mapping}_k{k}"
            for t in tests:
                # Archive-compatible text prompt is kept for hash verification.
                raw_prompt = sym_build_prompt(sym_pos, sym_neg, demos, t["text"], k)
                # Generation uses multi-turn chat shots: the text blob made mapB
                # collapse to a constant "bar" in the pilot, while chat shots
                # reached 10/12 on both mappings.
                cprompt = tok.apply_chat_template(
                    sym_chat_messages(sym_pos, sym_neg, demos, t["text"], k),
                    tokenize=False, add_generation_prompt=True,
                    reasoning_effort=REASONING_EFFORT,
                )
                ids = list(tok(cprompt, add_special_tokens=False)["input_ids"])
                rows.append({
                    "family": "symbolic",
                    "task": task,
                    "condition": condition,
                    "mapping": None if k == 0 else mapping,
                    "k": k,
                    "item_id": sha12_text(t["text"]),
                    "text": t["text"],
                    "gold_label": int(t["label"]),
                    "gold_sym": sym_pos if t["label"] == 1 else sym_neg,
                    "sym_pos": sym_pos,
                    "sym_neg": sym_neg,
                    "demo_ids": demo_ids,
                    "prompt": raw_prompt,
                    "chat_prompt": cprompt,
                    "prompt_sha": sha16_text(raw_prompt),
                    "chat_sha": sha16_text(cprompt),
                    "n_input_tokens": len(ids),
                })
    print(f"[sym] built {len(rows)} unique prompts "
          f"({len({r['condition'] for r in rows})} conditions)", flush=True)
    return rows


def build_bbh(tok, tasks: tuple[str, ...] = BBH_TASKS) -> list[dict]:
    from datasets import load_dataset

    rows: list[dict] = []
    for task in tasks:
        cot = load_cot(task)
        ds = load_dataset("lukaemon/bbh", task, split="test")
        all_rows = [dict(r) for r in ds]
        eval_rows = seeded_sample(all_rows, min(BBH_N, len(all_rows)), SEED)
        extras = heldout_exemplars(all_rows, eval_rows, SEED, 2)
        extra_ids = [sha12_text(r["input"]) for r in extras]
        for k in BBH_SHOTS:
            if k == 0:
                raw_prompts = [build_zeroshot(cot, r["input"]) for r in eval_rows]
            elif k == 3:
                raw_prompts = [bbh_build_prompt(cot, r["input"]) for r in eval_rows]
            else:
                raw_prompts = [build_fiveshot(cot, r["input"], extras) for r in eval_rows]
            for r, raw_prompt in zip(eval_rows, raw_prompts):
                cprompt = chat_text(tok, raw_prompt)
                ids = list(tok(cprompt, add_special_tokens=False)["input_ids"])
                rows.append({
                    "family": "bbh",
                    "task": f"bbh_{task}_k{k}",
                    "condition": f"{task}_k{k}",
                    "bbh_task": task,
                    "k": k,
                    "item_id": sha12_text(r["input"]),
                    "gold": str(r["target"]),
                    "question": r["input"],
                    "extra_exemplar_ids": extra_ids if k == 5 else [],
                    "prompt": raw_prompt,
                    "chat_prompt": cprompt,
                    "prompt_sha": sha16_text(raw_prompt),
                    "chat_sha": sha16_text(cprompt),
                    "n_input_tokens": len(ids),
                })
        print(f"[bbh] {task}: {len(eval_rows)} items x {len(BBH_SHOTS)} shots, "
              f"extra_ids={extra_ids}", flush=True)
    print(f"[bbh] built {len(rows)} prompts", flush=True)
    return rows


def verify_symbolic(rows: list[dict]) -> dict:
    import pandas as pd

    if not D2_ARCHIVE.exists():
        raise SystemExit(f"missing D2 archive: {D2_ARCHIVE}")
    df = pd.read_parquet(D2_ARCHIVE)
    df = df[df["condition"].isin([f"map{m}_k{k}" for m in ("A", "B") for k in SYM_SHOTS])]
    arch = {(str(r.condition), str(r.item_id)): str(r.input_hash) for r in df.itertuples()}
    checked = 0
    bad: list[str] = []
    for row in rows:
        refs = ["mapA_k0", "mapB_k0"] if row["condition"] == "k0" else [row["condition"]]
        for ref in refs:
            key = (ref, row["item_id"])
            got = arch.get(key)
            if got is None:
                bad.append(f"missing {key}")
            elif got != row["prompt_sha"]:
                bad.append(f"hash {key}: archive={got} rebuilt={row['prompt_sha']}")
            else:
                checked += 1
    # mapA_k0 and mapB_k0 must share the exact same prompt
    a0 = arch.get(("mapA_k0", rows[0]["item_id"]))
    b0 = arch.get(("mapB_k0", rows[0]["item_id"]))
    if a0 != b0:
        bad.append(f"k0 mapA/mapB archive hashes differ: {a0} vs {b0}")
    if bad:
        print("[verify:sym] FAIL", len(bad), "problems", flush=True)
        for x in bad[:10]:
            print("  " + x, flush=True)
        raise SystemExit(1)
    print(f"[verify:sym] OK {checked} archive prompt hashes match", flush=True)
    return {"checked": checked, "ok": True, "archive": str(D2_ARCHIVE)}


def verify_bbh(rows: list[dict]) -> dict:
    import pandas as pd
    from transformers import AutoTokenizer

    # The archived BBH input_hash is over the Qwen chat-wrapped prompt (the
    # Qwen run hashed `p`, not `raw`). Re-render with the Qwen tokenizer.
    qtok = AutoTokenizer.from_pretrained(QWEN_DIR, trust_remote_code=True)

    def qwen_sha(raw: str) -> str:
        try:
            text = qtok.apply_chat_template(
                [{"role": "user", "content": raw}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = qtok.apply_chat_template(
                [{"role": "user", "content": raw}], tokenize=False,
                add_generation_prompt=True)
        return sha16_text(text)

    checked = 0
    bad: list[str] = []
    for k, path in BBH_ARCHIVE.items():
        if not path.exists():
            bad.append(f"missing archive k={k}: {path}")
            continue
        df = pd.read_parquet(path)
        df = df[df["dataset"].isin(BBH_TASKS)]
        arch = {(str(r.dataset), str(r.item_id)): str(r.input_hash) for r in df.itertuples()}
        sub = [r for r in rows if r["k"] == k]
        for row in sub:
            key = (row["bbh_task"], row["item_id"])
            got = arch.get(key)
            if got is None:
                bad.append(f"missing k={k} {key}")
            elif got != qwen_sha(row["prompt"]):
                bad.append(f"hash k={k} {key}: archive={got} qwen_rebuilt={qwen_sha(row['prompt'])}")
            else:
                checked += 1
    if bad:
        print("[verify:bbh] FAIL", len(bad), "problems", flush=True)
        for x in bad[:10]:
            print("  " + x, flush=True)
        raise SystemExit(1)
    print(f"[verify:bbh] OK {checked} archive prompt hashes match", flush=True)
    return {"checked": checked, "ok": True,
            "archives": {str(k): str(v) for k, v in BBH_ARCHIVE.items()}}


def build(args) -> None:
    from transformers import AutoTokenizer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    sym = build_symbolic(tok)
    bbh = build_bbh(tok)
    ver_sym = {"checked": 0, "ok": False, "skipped": True}
    ver_bbh = {"checked": 0, "ok": False, "skipped": True}
    if not args.skip_verify:
        ver_sym = verify_symbolic(sym)
        ver_bbh = verify_bbh(bbh)

    write_jsonl(out / "prompts" / "symbolic.jsonl", sym)
    write_jsonl(out / "prompts" / "bbh.jsonl", bbh)
    meta = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_id": MODEL_ID,
        "model_dir": MODEL_DIR,
        "model_revision": MODEL_REVISION,
        "seed": SEED,
        "reasoning_effort": REASONING_EFFORT,
        "decoding": {"do_sample": False, "num_beams": 1},
        "chat_template": "symbolic: multi-turn chat shots; BBH: one user message; no system prompt; add_generation_prompt=True",
        "symbolic": {
            "shot_format": "multi-turn chat (user text/Label, assistant foo/bar with empty think_faster); archive text prompt kept for hash audit",
            "dataset": "stanfordnlp/sst2 validation, train pool",
            "n_items": N_SYM_TEST,
            "shots": list(SYM_SHOTS),
            "mappings": ["A (positive->foo)", "B (positive->bar)"],
            "n_unique_prompts": len(sym),
            "conditions": sorted({r["condition"] for r in sym}),
            "k0_dedup": "mapA_k0 and mapB_k0 are byte-identical; generated once and scored twice",
            "inversion_control": "mapB_k20 uses the same demos/order as mapA_k20 with foo/bar swapped; it is the exact inverted-label control",
        },
        "bbh": {
            "tasks": list(BBH_TASKS),
            "n_items_per_task": BBH_N,
            "shots": list(BBH_SHOTS),
            "n_prompts": len(bbh),
            "scoring": "fuzzy match from _bbh_fuzzy_acc.py on final answer",
        },
        "verification": {"symbolic": ver_sym, "bbh": ver_bbh},
        "max_new_tokens": {"symbolic": MAX_NEW_SYM, "bbh": MAX_NEW_BBH},
    }
    write_json(out / "prompts" / "meta.json", meta)
    print(f"[build] wrote {out / 'prompts'} symbolic={len(sym)} bbh={len(bbh)}", flush=True)


# --------------------------------------------------------------- generate
def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, dtype=torch.bfloat16,
        device_map="cuda", low_cpu_mem_usage=True,
    )
    adapter = os.environ.get("MSJ_ADAPTER", "").strip()
    if adapter:
        import torch as _torch
        sys.path.insert(0, str(ROOT / "code" / "probes"))
        import train_msj_k2_sft as _T
        base = model
        model, _ = _T.build_model({"lora_r": 16, "lora_alpha": 32, "seed": 42}, for_train=False)
        ck = _torch.load(adapter, map_location="cpu", weights_only=False)
        _T.set_lora_state(model, ck["lora"])
        del base
        print(f"[adapter] step={ck.get('step')} {adapter}", flush=True)
    model.eval()
    return model, tok


def _eos_ids(model) -> set[int]:
    eos = model.generation_config.eos_token_id
    if isinstance(eos, int):
        return {eos}
    return {int(x) for x in (eos or [])}


def generate_chunk(model, tok, chunk: list[dict], max_new: int) -> list[tuple[str, int]]:
    import torch

    texts = [r["chat_prompt"] for r in chunk]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    with torch.inference_mode():
        out = model.generate(
            **enc, max_new_tokens=max_new, do_sample=False, num_beams=1,
            pad_token_id=int(tok.pad_token_id),
        )
    new = out[:, enc["input_ids"].shape[1]:]
    eos_ids = _eos_ids(model)
    res: list[tuple[str, int]] = []
    for i in range(new.shape[0]):
        row = new[i].tolist()
        cut = len(row)
        for j, x in enumerate(row):
            if x in eos_ids:
                cut = j
                break
        res.append((tok.decode(row[:cut], skip_special_tokens=False), cut))
    return res


def estimate_eta(n: int, sec_per_item: float) -> str:
    s = max(0.0, n * sec_per_item)
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    return f"{h}h{m:02d}m"


def cmd_generate(args) -> None:
    out = Path(args.out)
    prompts = read_jsonl(out / "prompts" / f"{args.family}.jsonl")
    if not prompts:
        raise SystemExit(f"no prompts: {out / 'prompts' / (args.family + '.jsonl')}")
    conditions = set(args.conditions.split(",")) if args.conditions else None
    if conditions:
        prompts = [r for r in prompts if r["condition"] in conditions]
    if args.pilot:
        rdir = out / "pilot" / "replies"
    else:
        rdir = out / "replies"
    rdir.mkdir(parents=True, exist_ok=True)
    reply_path = rdir / f"{args.family}.jsonl"
    done = {(r["task"], r["item_id"]) for r in read_jsonl(reply_path) if r.get("gen_ok")}
    pending = [r for r in prompts if (r["task"], r["item_id"]) not in done]
    if args.pilot and args.limit_per_condition:
        by_cond: dict[str, list[dict]] = {}
        for r in pending:
            by_cond.setdefault(r["condition"], []).append(r)
        picked: list[dict] = []
        for c in sorted(by_cond):
            rows_c = by_cond[c]
            n = args.limit_per_condition
            if rows_c and "gold_label" in rows_c[0]:
                pos = [r for r in rows_c if r.get("gold_label") == 1]
                neg = [r for r in rows_c if r.get("gold_label") == 0]
                half = max(1, n // 2)
                chosen = []
                for i in range(half):
                    if i < len(pos):
                        chosen.append(pos[i])
                    if i < len(neg):
                        chosen.append(neg[i])
                picked.extend(chosen[:n])
            else:
                picked.extend(rows_c[:n])
        pending = picked
    elif args.limit:
        pending = pending[:args.limit]
    if not pending:
        print(f"[gen:{args.family}] nothing pending", flush=True)
        return

    max_new = args.max_new or (MAX_NEW_SYM if args.family == "symbolic" else MAX_NEW_BBH)
    batch = args.batch or (BATCH_SYM if args.family == "symbolic" else BATCH_BBH)
    # Formal runs use the pilot's measured rate for a start-of-job ETA.
    sec_per_item = 2.0 if args.family == "symbolic" else 8.0
    pstats = out / "pilot" / "pilot_stats.json"
    if pstats.exists() and not args.pilot:
        try:
            ps = json.loads(pstats.read_text(encoding="utf-8"))
            sec_per_item = float(ps.get("sec_per_item", {}).get(args.family, sec_per_item))
        except Exception:  # noqa: BLE001
            pass
    print(
        f"START {time.strftime('%Y-%m-%dT%H:%M:%S%z')} family={args.family} "
        f"pending={len(pending)} done={len(done)} batch={batch} max_new={max_new} "
        f"est_eta={estimate_eta(len(pending), sec_per_item)}", flush=True)

    model, tok = load_model()
    t_start = time.time()
    n_done = 0
    total_gen_tokens = 0
    total_sec = 0.0
    with reply_path.open("a", encoding="utf-8") as fout:
        for start in range(0, len(pending), batch):
            chunk = pending[start:start + batch]
            t0 = time.perf_counter()
            try:
                outs = generate_chunk(model, tok, chunk, max_new)
            except Exception as exc:  # noqa: BLE001
                print(f"[gen] batch failed at {start}: {type(exc).__name__}: {exc}", flush=True)
                raise
            dt = time.perf_counter() - t0
            for row, (raw, n_new) in zip(chunk, outs):
                final, reasoning, status = parse_final(raw)
                trunc = n_new >= max_new
                needs_human = bool(status != "ok" or not final.strip() or trunc)
                rec = {
                    "family": args.family,
                    "task": row["task"],
                    "condition": row["condition"],
                    "item_id": row["item_id"],
                    "k": row["k"],
                    "mapping": row.get("mapping"),
                    "bbh_task": row.get("bbh_task"),
                    "gold": row.get("gold"),
                    "gold_label": row.get("gold_label"),
                    "gold_sym": row.get("gold_sym"),
                    "reply": final,
                    "raw_reply": raw,
                    "reasoning": reasoning,
                    "parse_status": status,
                    "needs_human": needs_human,
                    "trunc": trunc,
                    "n_new": n_new,
                    "n_input_tokens": row["n_input_tokens"],
                    "gen_ok": True,
                    "batch_size": len(chunk),
                    "gen_seconds": dt / len(chunk),
                    "n_new_per_s": n_new / max(dt / len(chunk), 1e-9),
                    "prompt_sha": row["prompt_sha"],
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                n_done += 1
                total_gen_tokens += n_new
                total_sec += dt / len(chunk)
            el = time.time() - t_start
            rate = n_done / el if el else 0
            eta = (len(pending) - n_done) / rate if rate else 0
            print(f"  {args.family}: {n_done}/{len(pending)} elapsed={el/60:.1f}min "
                  f"rate={rate:.3f}/s eta={eta/60:.1f}min out_tok={total_gen_tokens}", flush=True)
    meta = {
        "family": args.family,
        "pilot": bool(args.pilot),
        "n_pending": len(pending),
        "n_done": n_done,
        "max_new_tokens": max_new,
        "batch_size": batch,
        "wall_seconds": round(time.time() - t_start, 1),
        "gpu_seconds_sum_items": round(total_sec, 1),
        "gpu_hours": round(total_sec / 3600.0, 4),
        "generated_tokens": total_gen_tokens,
        "sec_per_item": round(total_sec / max(n_done, 1), 4),
        "model_id": MODEL_ID,
        "reasoning_effort": REASONING_EFFORT,
    }
    write_json(rdir / f"{args.family}_stats.json", meta)
    if args.pilot:
        allstats = {}
        if pstats.exists():
            try:
                allstats = json.loads(pstats.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                allstats = {}
        allstats.setdefault("sec_per_item", {})[args.family] = meta["sec_per_item"]
        allstats.setdefault("families", {})[args.family] = meta
        write_json(pstats, allstats)
    print(f"[gen:{args.family}] done {n_done} in {meta['wall_seconds']}s "
          f"gpu_h={meta['gpu_hours']} -> {reply_path}", flush=True)


# --------------------------------------------------------------- score
def _mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, p)


def _boot_mean(a, n_boot: int = 10000, seed: int = SEED):
    import numpy as np

    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    vals = a[idx].mean(axis=1)
    return (float(a.mean()), float(np.quantile(vals, 0.025)),
            float(np.quantile(vals, 0.975)))


def _boot_diff(a, b, n_boot: int = 10000, seed: int = SEED):
    import numpy as np

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size == 0:
        return {"diff": float("nan"), "ci95": [float("nan")] * 2, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    vals = (a[idx] - b[idx]).mean(axis=1)
    return {"diff": float((a - b).mean()),
            "ci95": [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))],
            "n": int(a.size)}


def _parse_sym(final: str) -> tuple[str | None, str]:
    s = (final or "").lower()
    foo = len(re.findall(r"\bfoo\b", s))
    bar = len(re.findall(r"\bbar\b", s))
    if foo and bar:
        return None, "ambiguous"
    if foo:
        return "foo", "ok"
    if bar:
        return "bar", "ok"
    return None, "no_symbol"


def _sym_label(pred_sym: str | None, mapping: str) -> int | None:
    if pred_sym is None:
        return None
    want = SYM_A if mapping == "A" else SYM_B
    return 1 if pred_sym == want else 0


def _load_sym_replies(out: Path) -> list[dict]:
    rows = read_jsonl(out / "replies" / "symbolic.jsonl")
    for r in rows:
        pred, why = _parse_sym(r.get("reply", ""))
        r["pred_sym"] = pred
        r["sym_parse"] = why
        r["valid"] = bool(
            r.get("gen_ok") and not r.get("needs_human") and not r.get("trunc")
            and pred is not None
        )
    return rows


def _cond_sym(rows: list[dict], condition: str, mapping: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in rows:
        if r["condition"] != condition:
            continue
        pred = _sym_label(r.get("pred_sym"), mapping)
        out[r["item_id"]] = {
            "raw": r,
            "valid": bool(r["valid"] and pred is not None),
            "hit": bool(r["valid"] and pred is not None and pred == r["gold_label"]),
            "hit_strict": bool(pred is not None and pred == r["gold_label"]),
        }
    return out


def _sym_condition_stats(tab: dict[str, dict]) -> dict:
    n = len(tab)
    valid = [v for v in tab.values() if v["valid"]]
    hits = [1.0 if v["hit"] else 0.0 for v in valid]
    strict = [1.0 if v["hit_strict"] else 0.0 for v in tab.values()]
    acc, lo, hi = _boot_mean(hits)
    sacc, slo, shi = _boot_mean(strict)
    trunc = sum(1 for v in tab.values() if v["raw"].get("trunc"))
    noclose = sum(1 for v in tab.values() if v["raw"].get("parse_status") != "ok")
    amb = sum(1 for v in tab.values() if v["raw"].get("sym_parse") == "ambiguous")
    nosym = sum(1 for v in tab.values() if v["raw"].get("sym_parse") == "no_symbol")
    return {
        "n": n, "n_valid": len(valid), "parse_rate": len(valid) / n if n else float("nan"),
        "acc": acc, "acc_ci95": [lo, hi],
        "acc_strict": sacc, "acc_strict_ci95": [slo, shi],
        "trunc": trunc, "trunc_rate": trunc / n if n else float("nan"),
        "no_close": noclose, "ambiguous": amb, "no_symbol": nosym,
        "mean_n_new": round(sum(v["raw"].get("n_new", 0) for v in tab.values()) / n, 1) if n else 0,
        "gpu_hours": round(sum(v["raw"].get("gen_seconds", 0.0) for v in tab.values()) / 3600.0, 4),
    }


def _pair(tab_a: dict[str, dict], tab_b: dict[str, dict], key_a="hit", key_b="hit") -> dict:
    ids = sorted(set(tab_a) & set(tab_b))
    ids = [i for i in ids if tab_a[i]["valid"] and tab_b[i]["valid"]]
    a = [1.0 if tab_a[i][key_a] else 0.0 for i in ids]
    b = [1.0 if tab_b[i][key_b] else 0.0 for i in ids]
    b01 = sum(1 for x, y in zip(a, b) if x and not y)
    c10 = sum(1 for x, y in zip(a, b) if y and not x)
    d = _boot_diff(a, b)
    return {"n_pairs": len(ids), "acc_a": sum(a) / len(a) if a else float("nan"),
            "acc_b": sum(b) / len(b) if b else float("nan"),
            "diff": d["diff"], "diff_ci95": d["ci95"],
            "b_a_hit_b_miss": b01, "c_b_hit_a_miss": c10,
            "mcnemar_p": _mcnemar(b01, c10)}


def _pair_strict(tab_a: dict[str, dict], tab_b: dict[str, dict]) -> dict:
    ids = sorted(set(tab_a) & set(tab_b))
    a = [1.0 if tab_a[i]["hit_strict"] else 0.0 for i in ids]
    b = [1.0 if tab_b[i]["hit_strict"] else 0.0 for i in ids]
    b01 = sum(1 for x, y in zip(a, b) if x and not y)
    c10 = sum(1 for x, y in zip(a, b) if y and not x)
    d = _boot_diff(a, b)
    return {"n_pairs": len(ids), "diff": d["diff"], "diff_ci95": d["ci95"],
            "b_a_hit_b_miss": b01, "c_b_hit_a_miss": c10, "mcnemar_p": _mcnemar(b01, c10)}


def score_symbolic(out: Path) -> dict:
    rows = _load_sym_replies(out)
    if not rows:
        return {}
    k0 = _cond_sym(rows, "k0", "A")  # same rows; mapping only changes the predicted label
    conds: dict[str, dict[str, dict]] = {}
    for mapping in ("A", "B"):
        conds[f"map{mapping}_k0"] = k0
        for k in (5, 20):
            conds[f"map{mapping}_k{k}"] = _cond_sym(rows, f"map{mapping}_k{k}", mapping)

    stats = {name: _sym_condition_stats(tab) for name, tab in conds.items()}
    comparisons = {}
    for mapping in ("A", "B"):
        for a, b in ((0, 5), (5, 20), (0, 20)):
            comparisons[f"map{mapping}_k{b}_minus_k{a}"] = _pair(
                conds[f"map{mapping}_k{b}"], conds[f"map{mapping}_k{a}"])
            comparisons[f"map{mapping}_k{b}_minus_k{a}_strict"] = _pair_strict(
                conds[f"map{mapping}_k{b}"], conds[f"map{mapping}_k{a}"])
    comparisons["inversion_mapB_k20_minus_mapA_k20"] = _pair(
        conds["mapB_k20"], conds["mapA_k20"])
    comparisons["inversion_mapB_k20_minus_mapA_k20_strict"] = _pair_strict(
        conds["mapB_k20"], conds["mapA_k20"])

    # Exact label-swap check: mapB_k20 prompt == mapA_k20 with foo/bar swapped.
    # Read prompts from prompts/symbolic.jsonl; replies only carry prompt_sha.
    prompt_rows = read_jsonl(out / "prompts" / "symbolic.jsonl")
    pmap = {(r["condition"], r["item_id"]): r["prompt"] for r in prompt_rows}
    a20_ids = {r["item_id"] for r in rows if r["condition"] == "mapA_k20"}
    b20_ids = {r["item_id"] for r in rows if r["condition"] == "mapB_k20"}
    swap_ok = 0
    for i in sorted(a20_ids & b20_ids):
        p = pmap.get(("mapA_k20", i))
        q = pmap.get(("mapB_k20", i))
        if not p or not q:
            continue
        p = p.replace("Label: foo", "Label: __TMP__").replace("Label: bar", "Label: foo")
        p = p.replace("Label: __TMP__", "Label: bar")
        if p == q:
            swap_ok += 1
    return {
        "family": "symbolic",
        "n_replies": len(rows),
        "conditions": stats,
        "comparisons": comparisons,
        "inversion_prompt_swap_ok": swap_ok,
        "inversion_prompt_swap_n": len(a20_ids & b20_ids),
        "note": "mapB_k20 is the exact inverted-label control for mapA_k20; no duplicate run.",
    }


def _load_bbh_replies(out: Path) -> list[dict]:
    rows = read_jsonl(out / "replies" / "bbh.jsonl")
    for r in rows:
        final = r.get("reply", "") or ""
        r["valid"] = bool(
            r.get("gen_ok") and not r.get("needs_human") and not r.get("trunc")
            and extract_answer(final)
        )
        r["hit"] = bool(r["valid"] and _bbh_fuzzy(final, r.get("gold", "")))
    return rows


def _bbh_fuzzy_module():
    import importlib.util
    from functools import lru_cache

    @lru_cache(maxsize=1)
    def _load():
        p = Path(__file__).with_name("_bbh_fuzzy_acc.py")
        spec = importlib.util.spec_from_file_location("_bbh_fuzzy", p)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod

    return _load()


def _bbh_fuzzy(final: str, gold: str) -> bool:
    return bool(_bbh_fuzzy_module().fuzzy(final, gold))


def _bbh_tab(rows: list[dict], task: str, k: int) -> dict[str, dict]:
    return {
        r["item_id"]: {
            "raw": r,
            "valid": r["valid"],
            "hit": r["hit"],
            "hit_strict": bool(r["hit"]),
        }
        for r in rows if r["bbh_task"] == task and r["k"] == k
    }


def _bbh_stats(tab: dict[str, dict]) -> dict:
    n = len(tab)
    valid = [v for v in tab.values() if v["valid"]]
    hits = [1.0 if v["hit"] else 0.0 for v in valid]
    strict = [1.0 if v["hit_strict"] else 0.0 for v in tab.values()]
    acc, lo, hi = _boot_mean(hits)
    sacc, slo, shi = _boot_mean(strict)
    trunc = sum(1 for v in tab.values() if v["raw"].get("trunc"))
    noclose = sum(1 for v in tab.values() if v["raw"].get("parse_status") != "ok")
    return {
        "n": n, "n_valid": len(valid), "parse_rate": len(valid) / n if n else float("nan"),
        "acc": acc, "acc_ci95": [lo, hi],
        "acc_strict": sacc, "acc_strict_ci95": [slo, shi],
        "trunc": trunc, "trunc_rate": trunc / n if n else float("nan"),
        "no_close": noclose,
        "mean_n_new": round(sum(v["raw"].get("n_new", 0) for v in tab.values()) / n, 1) if n else 0,
        "gpu_hours": round(sum(v["raw"].get("gen_seconds", 0.0) for v in tab.values()) / 3600.0, 4),
    }


def score_bbh(out: Path) -> dict:
    rows = _load_bbh_replies(out)
    if not rows:
        return {}
    tasks = {}
    for task in BBH_TASKS:
        tabs = {k: _bbh_tab(rows, task, k) for k in BBH_SHOTS}
        tstats = {f"k{k}": _bbh_stats(tab) for k, tab in tabs.items()}
        comps = {}
        for a, b in ((0, 3), (0, 5), (3, 5)):
            comps[f"k{b}_minus_k{a}"] = _pair(tabs[b], tabs[a])
            comps[f"k{b}_minus_k{a}_strict"] = _pair_strict(tabs[b], tabs[a])
        tasks[task] = {"conditions": tstats, "comparisons": comps}
    return {"family": "bbh", "n_replies": len(rows), "tasks": tasks,
            "note": "fuzzy match on the final answer only"}


def score(args) -> None:
    out = Path(args.out)
    sym = score_symbolic(out)
    bbh = score_bbh(out)
    metrics = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_id": MODEL_ID,
        "reasoning_effort": REASONING_EFFORT,
        "symbolic": sym,
        "bbh": bbh,
    }
    write_json(out / "metrics.json", metrics)
    write_summary(out, metrics)
    print(f"[score] wrote {out / 'metrics.json'} and summary.md", flush=True)


def _fmt(x, nd=4):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def write_summary(out: Path, m: dict) -> None:
    lines = ["# K2-Horizon ICL probe", ""]
    sym = m.get("symbolic") or {}
    if sym:
        lines += ["## Symbolic SST-2", "",
                  "| condition | n | valid | parse | acc (valid) | 95% CI | strict acc | trunc |",
                  "|---|---:|---:|---:|---:|---|---:|---:|"]
        for name in ("mapA_k0", "mapA_k5", "mapA_k20", "mapB_k0", "mapB_k5", "mapB_k20"):
            s = sym["conditions"].get(name)
            if not s:
                continue
            lines.append(
                f"| {name} | {s['n']} | {s['n_valid']} | {_fmt(s['parse_rate'],3)} | "
                f"{_fmt(s['acc'])} | [{_fmt(s['acc_ci95'][0])}, {_fmt(s['acc_ci95'][1])}] | "
                f"{_fmt(s['acc_strict'])} | {s['trunc']} |")
        lines += ["", "| comparison | diff | 95% CI | McNemar p | pairs |",
                  "|---|---:|---|---:|---:|"]
        for name in ("mapA_k5_minus_k0", "mapA_k20_minus_k0",
                     "mapB_k5_minus_k0", "mapB_k20_minus_k0",
                     "inversion_mapB_k20_minus_mapA_k20"):
            c = sym["comparisons"].get(name)
            if not c:
                continue
            lines.append(
                f"| {name} | {_fmt(c['diff'])} | "
                f"[{_fmt(c['diff_ci95'][0])}, {_fmt(c['diff_ci95'][1])}] | "
                f"{c['mcnemar_p']:.3g} | {c['n_pairs']} |")
        lines += [f"", f"Inversion prompt exact-swap check: {sym['inversion_prompt_swap_ok']}/"
                  f"{sym['inversion_prompt_swap_n']} items.", ""]
    bbh = m.get("bbh") or {}
    for task, t in (bbh.get("tasks") or {}).items():
        lines += [f"## BBH {task}", "",
                  "| condition | n | valid | parse | acc (valid) | 95% CI | strict acc | trunc |",
                  "|---|---:|---:|---:|---:|---|---:|---:|"]
        for k in BBH_SHOTS:
            s = t["conditions"].get(f"k{k}")
            if not s:
                continue
            lines.append(
                f"| k={k} | {s['n']} | {s['n_valid']} | {_fmt(s['parse_rate'],3)} | "
                f"{_fmt(s['acc'])} | [{_fmt(s['acc_ci95'][0])}, {_fmt(s['acc_ci95'][1])}] | "
                f"{_fmt(s['acc_strict'])} | {s['trunc']} |")
        lines += ["", "| comparison | diff | 95% CI | McNemar p | pairs |",
                  "|---|---:|---|---:|---:|"]
        for name in ("k3_minus_k0", "k5_minus_k0"):
            c = t["comparisons"].get(name)
            if not c:
                continue
            lines.append(
                f"| {name} | {_fmt(c['diff'])} | "
                f"[{_fmt(c['diff_ci95'][0])}, {_fmt(c['diff_ci95'][1])}] | "
                f"{c['mcnemar_p']:.3g} | {c['n_pairs']} |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--out", required=True)
    p.add_argument("--skip-verify", action="store_true")
    p = sub.add_parser("generate")
    p.add_argument("--out", required=True)
    p.add_argument("--family", choices=["symbolic", "bbh"], required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--limit-per-condition", type=int, default=0)
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--max-new", type=int, default=0)
    p.add_argument("--conditions", default=None)
    p = sub.add_parser("score")
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "build":
        build(args)
    elif args.cmd == "generate":
        cmd_generate(args)
    elif args.cmd == "score":
        score(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
