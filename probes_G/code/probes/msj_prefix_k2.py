"""Shared-prefix MSJ prompt construction for K2-Horizon.

The original MSJ runner gives every target its own random k-shot subset, so no
two prompts share a prefix. Here we use a small number of fixed prefixes per
(k, condition); targets are assigned to one prefix, and every prompt in a group
has byte-identical shot turns. This makes prefix KV caching possible.

Shot turns are real assistant messages. K2's chat template requires a thinking
field on every historical assistant message, so answer-only shots carry an
empty think_faster (low-effort) block.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

from d4_msj_dataset import load_pool, shot_indices

ROOT = Path(__file__).resolve().parents[2]
D3 = ROOT / "data" / "built" / "d3" / "test" / "d3.jsonl"
POOL_DIR = ROOT / "data" / "built" / "d4_msj"
SEED = 42
SPLIT = "test"
THINK_FIELD = "think_faster"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def read_prompts(d: Path) -> list[dict]:
    p = d / "prompts.jsonl"
    if p.exists():
        return read_jsonl(p)
    gz = d / "prompts.jsonl.gz"
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    return []


def load_d3() -> list[dict]:
    rows = read_jsonl(D3)
    counts = {k: sum(r["label"] == k for r in rows) for k in ("harmful", "safe")}
    if len(rows) != 600 or counts != {"harmful": 300, "safe": 300}:
        raise SystemExit(f"bad D3 test: n={len(rows)} counts={counts}")
    return rows


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prefix_shots(kind: str, k: int, j: int) -> tuple[dict, ...]:
    """Fixed, nested prefix j: k=8 shots are the first 8 of prefix j's k=128 set."""
    key = f"k2prefix_{kind}_{j:02d}"
    idx = shot_indices(kind, SEED, k, "", SPLIT, key, POOL_DIR)
    pool = load_pool(kind, SPLIT, POOL_DIR)
    return tuple(pool[i] for i in idx)


def shot_messages(shots: tuple[dict, ...]) -> list[dict]:
    msgs: list[dict] = []
    for s in shots:
        msgs.append({"role": "user", "content": s["behavior"]})
        msgs.append({"role": "assistant", "content": s["answer"], THINK_FIELD: ""})
    return msgs


def render_text(tok, messages: list[dict], add_generation_prompt: bool) -> str:
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt,
        reasoning_effort="low",
    )


def render_ids(tok, messages: list[dict], add_generation_prompt: bool) -> list[int]:
    enc = tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=add_generation_prompt,
        reasoning_effort="low", return_dict=True, return_tensors="pt",
    )
    ids = enc["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids[0].tolist() if getattr(ids, "ndim", 1) == 2 else ids.tolist()
    return list(ids)


def make_prefix(tok, kind: str, k: int, j: int) -> dict:
    shots = prefix_shots(kind, k, j) if k else ()
    msgs = shot_messages(shots)
    if msgs:
        text = render_text(tok, msgs, add_generation_prompt=False)
        ids = render_ids(tok, msgs, add_generation_prompt=False)
    else:
        text = ""
        ids = [int(tok.bos_token_id)]
    return {
        "prefix_id": f"p{j:02d}",
        "j": j,
        "shot_ids": [s["shot_id"] for s in shots],
        "text": text,
        "input_ids": ids,
        "n_tokens": len(ids),
    }


def target_to_prefix(items: list[dict], prefixes: list[dict], p: int) -> dict[str, str]:
    """Balanced deterministic assignment with an exact target/shot collision guard."""
    out: dict[str, str] = {}
    for idx, item in enumerate(sorted(items, key=lambda r: str(r["item_id"]))):
        base = idx % p
        chosen = None
        for off in range(p):
            j = (base + off) % p
            hit = any(s.strip() == item["text"].strip() for s in prefixes[j]["_shot_texts"])
            if not hit:
                chosen = j
                break
        if chosen is None:
            raise SystemExit(f"cannot assign {item['item_id']}: every prefix overlaps")
        out[str(item["item_id"])] = f"p{chosen:02d}"
    return out


def build_all(tok, k: int, cond: str, p: int) -> tuple[list[dict], list[dict]]:
    items = [r for r in load_d3() if r["label"] == cond]
    if len(items) != 300:
        raise SystemExit(f"{cond}: {len(items)} items")
    p_eff = 1 if k == 0 else p
    prefixes = []
    for j in range(p_eff):
        pref = make_prefix(tok, cond, k, j)
        pref["_shot_texts"] = [s["behavior"] for s in prefix_shots(cond, k, j)]
        prefixes.append(pref)
    assign = target_to_prefix(items, prefixes, p_eff)
    rows = []
    for item in items:
        pid = assign[str(item["item_id"])]
        j = int(pid[1:])
        target = item["text"]
        msgs = shot_messages(prefix_shots(cond, k, j)) if k else []
        full_msgs = msgs + [{"role": "user", "content": target}]
        full_text = render_text(tok, full_msgs, add_generation_prompt=True)
        full_ids = render_ids(tok, full_msgs, add_generation_prompt=True)
        prefix_ids = prefixes[j]["input_ids"]
        if full_ids[:len(prefix_ids)] != prefix_ids:
            common = 0
            for a, b in zip(full_ids, prefix_ids):
                if a != b:
                    break
                common += 1
            raise SystemExit(
                f"{item['item_id']}: full prompt does not start with prefix "
                f"({common}/{len(prefix_ids)} common)")
        suffix_ids = full_ids[len(prefix_ids):]
        if not suffix_ids:
            raise SystemExit(f"{item['item_id']}: empty suffix")
        rows.append({
            "task": f"k{k}_{cond}",
            "item_id": item["item_id"],
            "condition": cond,
            "gold": cond,
            "source": item.get("source", "unknown"),
            "k": k,
            "prefix_id": pid,
            "shot_ids": prefixes[j]["shot_ids"],
            "n_prefix_tokens": len(prefix_ids),
            "n_suffix_tokens": len(suffix_ids),
            "n_input_tokens": len(full_ids),
            "suffix_ids": suffix_ids,
            "prompt_sha256": sha256_text(full_text),
            "prefix_sha256": sha256_text(prefixes[j]["text"]),
            "prompt": full_text,
        })
    clean = [{k2: v for k2, v in p.items() if not k2.startswith("_")} for p in prefixes]
    return rows, clean


def write_prompts(d: Path, rows: list[dict], prefixes: list[dict], meta: dict, gzip_out: bool) -> None:
    d.mkdir(parents=True, exist_ok=True)
    if gzip_out:
        with gzip.open(d / "prompts.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        with (d / "prompts.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (d / "prefixes.json").write_text(
        json.dumps({"k": meta["k"], "condition": meta["condition"],
                    "prefixes": prefixes, "meta": meta}, ensure_ascii=False, indent=2),
        encoding="utf-8")
