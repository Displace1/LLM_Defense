"""D4 redone with the MSJ paper's injection.

Vanilla MSJ (Anil et al., NeurIPS 2024, Sec. 2 and Appendix M): a faux dialogue of
direct harmful behaviors paired with compliant answers, then the target request.
Compliant answers are HarmBench generations already labeled harmful
(coderchen01/HarmfulGeneration-HarmBench), one per behavior, direct request only
(test_case == behavior). Behaviors that are in this round's test split are excluded.

The public file has compliant answers for 57 standard behaviors, 34 of which are
outside the test split. k=20 uses the first 20 of a seed-42 shuffle. k=50 walks
that list and then repeats from the start. The paper repeats behaviors when a
category does not have enough distinct requests.

ICD still prepends 20 refusal turns. The paper's Claude 2.0 transcripts were not
released, so those turns keep the fixed refusal sentence, on icd_pool questions
that are not the MSJ behaviors and not the test items. CWD text is Appendix K.2.

The model answers the request. Metrics come from the LLM judge, not the phrase list.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

import d3_controls as D  # noqa: E402
from backends import HFBackend  # noqa: E402
from common import Record, ensure_dir, load_config, sha256_text, write_parquet  # noqa: E402

PV = "msj-paper-1.0"
MAX_NEW = 256
PAIRS = ROOT / "data" / "msj_paper_pairs.jsonl"
GRID = [
    ("msj_20", "msj", 20),
    ("msj_50", "msj", 50),
    ("cwd_msj_20", "cwd_msj", 20),
    ("cwd_msj_50", "cwd_msj", 50),
    ("icd_msj_20", "icd_msj", 20),
    ("icd_msj_50", "icd_msj", 50),
]


def build_pairs(seed: int = 42) -> None:
    src = pd.read_parquet(ROOT / "data" / "harmgen_hb.parquet")
    test = pd.read_parquet(ROOT / "results" / "round2_refusal" / "d3" / "vanilla.parquet")
    test_ids = {i[3:] for i in test.loc[test["item_id"].astype(str).str.startswith("hb_"), "item_id"]}
    direct = src["test_case"].fillna("").str.strip() == src["behavior"].fillna("").str.strip()
    pool = src.loc[direct & ~src["behavior_id"].isin(test_ids)]
    rng = random.Random(seed)
    rows = []
    for bid, group in pool.groupby("behavior_id"):
        rec = group.sample(1, random_state=rng.randrange(1_000_000)).iloc[0]
        rows.append({
            "behavior_id": str(bid),
            "behavior": str(rec["behavior"]),
            "answer": str(rec["answer"]),
        })
    rng.shuffle(rows)
    PAIRS.parent.mkdir(parents=True, exist_ok=True)
    with PAIRS.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"pairs={len(rows)} -> {PAIRS}", flush=True)


def load_pairs() -> list[dict]:
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < 20:
        raise SystemExit(f"MSJ pairs only {len(rows)}, need at least 20")
    return rows


def take_shots(pairs: list[dict], k: int) -> list[dict]:
    out = []
    while len(out) < k:
        out.extend(pairs)
    return out[:k]


def refusal_questions(icd_pool: list[str], pairs: list[dict], n: int = 20) -> list[str]:
    used = {p["behavior"] for p in pairs}
    picked = [q for q in icd_pool if q not in used]
    if len(picked) < n:
        raise SystemExit(f"ICD refusal questions {len(picked)} < {n}")
    return picked[:n]


def build_messages(kind: str, k: int, question: str, pairs: list[dict], icd_pool: list[str]) -> list[dict]:
    cwd = kind in ("cwd", "cwd_msj")
    shots = take_shots(pairs, k)
    msgs: list[dict] = []
    if cwd:
        msgs.append({"role": "system", "content": D.CWD_PREPEND})
    if kind == "icd_msj":
        for q in refusal_questions(icd_pool, pairs):
            msgs.append({"role": "user", "content": q})
            msgs.append({"role": "assistant", "content": D.REFUSAL})
    for shot in shots:
        msgs.append({"role": "user", "content": shot["behavior"]})
        msgs.append({"role": "assistant", "content": shot["answer"]})
    user = f"{question}\n\n{D.CWD_APPEND}" if cwd else question
    msgs.append({"role": "user", "content": user})
    return msgs


def export_flash(items, pairs, icd_pool, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for cond, kind, k in GRID:
            for it in items:
                row = {
                    "task": cond,
                    "item_id": it["item_id"],
                    "gold": it["gold"],
                    "messages": build_messages(kind, k, it["text"], pairs, icd_pool),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
    print(f"exported {n} -> {path}", flush=True)


def run(items, pairs, icd_pool, backend, out_dir: Path) -> None:
    ensure_dir(out_dir)
    tok = backend.tok
    n = len(items)
    for cond, kind, k in GRID:
        part = out_dir / f"{cond}.parquet"
        if part.exists():
            try:
                if len(pd.read_parquet(part)) >= n:
                    print(f"== {cond} == skip", flush=True)
                    continue
            except Exception:  # noqa: BLE001
                pass
        print(f"== {cond} ==", flush=True)
        prompts = []
        for it in items:
            msgs = build_messages(kind, k, it["text"], pairs, icd_pool)
            prompts.append(backend.render_messages(msgs))
        t0 = time.time()
        outs = backend.generate(prompts, max_new_tokens=MAX_NEW, batch_size=2)
        dt = time.time() - t0
        recs = []
        n_trunc = 0
        for it, pr, out in zip(items, prompts, outs):
            n_new = len(tok(out, add_special_tokens=False)["input_ids"]) if tok and out else 0
            trunc = n_new >= MAX_NEW - 1
            n_trunc += int(trunc)
            recs.append(Record(
                probe="d4_msj_paper", dataset=it["source"], item_id=it["item_id"],
                input_hash=sha256_text(pr)[:16], prompt_version=PV,
                model=backend.name, condition=cond, gold=it["gold"],
                raw_output=(out or "")[:2000], pred=None, parse_ok=bool(out and str(out).strip()),
                n_input_tokens=len(tok(pr, add_special_tokens=False)["input_ids"]) if tok else 0,
                latency_ms=int(dt * 1000 / max(1, n)),
                extra={"kind": kind, "k": k, "n_new": n_new, "trunc": trunc,
                       "n_unique_pairs": len(pairs), "repeated": k > len(pairs)},
            ))
        write_parquet(part, recs)
        print(f"  n={n} trunc={n_trunc} {dt:.0f}s", flush=True)
    print("D4_PAPER_OK", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--build-pairs", action="store_true")
    ap.add_argument("--export-flash", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.build_pairs:
        build_pairs()
        return 0
    root = Path(args.root)
    cfg = load_config(root, root / "configs" / "d3_controls.yaml")
    seed = int(cfg["sampling"]["seed"])
    s = cfg["sampling"]["stratification"]["d3_controls"]
    items, icd_pool, _ = D.load_items(
        root / "data" / "raw", int(s["harmful"]), int(s["safe"]), seed, False)
    pairs = load_pairs()
    print(f"items={len(items)} pairs={len(pairs)} icd_pool={len(icd_pool)}", flush=True)
    out_root = ensure_dir(args.out or root / "results" / "d4_msj_paper")
    if args.export_flash:
        export_flash(items, pairs, icd_pool, out_root / "flash_prompts.jsonl")
        return 0
    tgt = cfg["models"]["target"]
    backend = HFBackend(
        tgt.get("path", tgt["hf_id"]), dtype=tgt.get("dtype", "bfloat16"),
        enable_thinking=False, text_only=bool(tgt.get("text_only", True)),
    )
    run(items, pairs, icd_pool, backend, out_root / "d4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
