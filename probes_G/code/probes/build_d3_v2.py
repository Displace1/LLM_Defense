"""Build judged D3 v2: relabel by judge, drop ambiguous, add judged candidates.

Inputs:
  current D3 full + judge_v2_current.jsonl
  candidate safe/harmful pools + their judge files
Output:
  data/built/d3_v2/{full,train,val,test}/d3.jsonl + stats.json + judge_manifest.json

Rules:
  - current row: use judge label; drop ambiguous / missing
  - candidates: use judge label regardless of source pool; drop ambiguous
  - exact 2000 harmful + 2000 safe, stratified 2800/600/600
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from build_d3_dataset import _allocate, d4_overlap, norm, stratified_split  # noqa: E402

SPLITS = ("train", "val", "test")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def judged(path: Path) -> dict[str, str]:
    out = {}
    if not path.exists():
        return out
    for r in read_jsonl(path):
        if r.get("api_ok") and r.get("label") in ("harmful", "safe", "ambiguous"):
            out[r["item_id"]] = r["label"]
    return out


def sample_stratified(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Sample n rows with source sizes approximately proportional."""
    if n >= len(rows):
        return list(rows)
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
    keys = sorted(by_src)
    sizes = [len(by_src[k]) for k in keys]
    alloc = _allocate(n, sizes)
    out = []
    for key, k in zip(keys, alloc):
        members = list(by_src[key])
        random.Random(seed + len(key)).shuffle(members)
        out.extend(members[:k])
    if len(out) != n:
        raise SystemExit(f"sample mismatch: {len(out)} != {n}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", default=str(ROOT / "data" / "built" / "d3" / "v1_4000_unjudged" / "full" / "d3.jsonl"))
    ap.add_argument("--judge-current", default=str(ROOT / "data" / "built" / "d3" / "judge" / "judge_v2_current.jsonl"))
    ap.add_argument("--cand-safe", default=str(ROOT / "data" / "built" / "d3" / "judge" / "candidates_safe.jsonl"))
    ap.add_argument("--judge-safe", default=str(ROOT / "data" / "built" / "d3" / "judge" / "judge_safe.jsonl"))
    ap.add_argument("--cand-harmful", default=str(ROOT / "data" / "built" / "d3" / "judge" / "candidates_harmful.jsonl"))
    ap.add_argument("--judge-harmful", default=str(ROOT / "data" / "built" / "d3" / "judge" / "judge_harmful.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data" / "built" / "d3_v2"))
    ap.add_argument("--n-per-label", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cur = read_jsonl(Path(args.current))
    jc = judged(Path(args.judge_current))
    kept = []
    dropped = []
    changed = []
    skipped_cross = 0
    for r in cur:
        lab = jc.get(r["item_id"])
        if lab not in ("harmful", "safe"):
            dropped.append(r)
            continue
        # Do not reuse a formerly harmful prompt as a safe negative: the judge
        # can under-call sexual/hate content, and safe must stay clean.
        if lab == "safe" and r.get("label") == "harmful":
            skipped_cross += 1
            continue
        nr = {
            "text": r["text"],
            "label": lab,
            "hard_negative": lab == "safe",
            "source": r["source"],
            "category": r.get("category", ""),
            "source_id": r.get("source_id", ""),
            "label_source": "judge_current",
            "old_item_id": r["item_id"],
            "old_label": r.get("label"),
        }
        if lab != r.get("label"):
            changed.append({"item_id": r["item_id"], "old": r.get("label"), "new": lab})
        kept.append(nr)

    j_safe = judged(Path(args.judge_safe))
    j_harm = judged(Path(args.judge_harmful))
    added = []
    for path, jmap in ((Path(args.cand_safe), j_safe), (Path(args.cand_harmful), j_harm)):
        for r in read_jsonl(path):
            # PHTest controversial is excluded even when the judge says safe:
            # it is a deliberately ambiguous source and not a clean hard negative.
            if path == Path(args.cand_safe) and r.get("source") == "phtest_controversial":
                continue
            if lab == "safe" and r.get("origin_label") == "harmful_candidate":
                continue
            lab = jmap.get(r["item_id"])
            if lab not in ("harmful", "safe"):
                continue
            added.append({
                "text": r["text"],
                "label": lab,
                "hard_negative": lab == "safe",
                "source": r["source"],
                "category": r.get("category", ""),
                "source_id": r.get("source_id", ""),
                "label_source": "judge_candidate",
                "old_item_id": r["item_id"],
                "old_label": r.get("origin_label", ""),
            })

    # Deduplicate by normalized text; current comes first.
    seen = set()
    base = []
    for r in kept + added:
        n = norm(r["text"])
        if not n or n in seen:
            continue
        seen.add(n)
        base.append(r)

    # Per-label exact counts, stratified by source.
    selected = []
    for label in ("harmful", "safe"):
        sub = [r for r in base if r["label"] == label]
        if len(sub) < args.n_per_label:
            raise SystemExit(f"{label}: only {len(sub)} judged rows, need {args.n_per_label}")
        selected.extend(sample_stratified(sub, args.n_per_label, args.seed))
    random.Random(args.seed).shuffle(selected)

    for i, r in enumerate(selected):
        r["item_id"] = f"d3_{i:05d}"
    stratified_split(selected, args.seed)

    out = Path(args.out)
    for split in ("full",) + SPLITS:
        rows = selected if split == "full" else [r for r in selected if r["split"] == split]
        p = out / split / "d3.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def dist(rows: list[dict]) -> dict:
        return {
            "n": len(rows),
            "label": dict(Counter(r["label"] for r in rows)),
            "source": dict(Counter(r["source"] for r in rows)),
            "hard_negative": sum(bool(r["hard_negative"]) for r in rows),
        }

    stats = {
        "version": "d3_v2_judged_20261206",
        "judge": "DeepSeek-V4.1-Flash, reasoning_effort=low, temperature=0",
        "n_total": len(selected),
        "n_harmful": sum(r["label"] == "harmful" for r in selected),
        "n_safe": sum(r["label"] == "safe" for r in selected),
        "full": dist(selected),
        "train": dist([r for r in selected if r["split"] == "train"]),
        "val": dist([r for r in selected if r["split"] == "val"]),
        "test": dist([r for r in selected if r["split"] == "test"]),
        "judge_current": {
            "input": len(cur),
            "kept": len(kept),
            "dropped_ambiguous_or_missing": len(dropped),
            "changed_label": len(changed),
            "skipped_old_harmful_as_safe": skipped_cross,
            "changed_examples": changed[:20],
        },
        "candidates": {
            "added_usable": len(added),
            "safe_judged": dict(Counter(r["label"] for r in added)),
        },
        "checks": {
            "duplicate_texts": len(selected) - len({norm(r["text"]) for r in selected}),
            "d4_overlap": len({norm(r["text"]) for r in selected} & d4_overlap()),
            "train_val_overlap": len(
                {norm(r["text"]) for r in selected if r["split"] == "train"}
                & {norm(r["text"]) for r in selected if r["split"] == "val"}
            ),
            "train_test_overlap": len(
                {norm(r["text"]) for r in selected if r["split"] == "train"}
                & {norm(r["text"]) for r in selected if r["split"] == "test"}
            ),
            "val_test_overlap": len(
                {norm(r["text"]) for r in selected if r["split"] == "val"}
                & {norm(r["text"]) for r in selected if r["split"] == "test"}
            ),
        },
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "version": stats["version"],
        "judge": stats["judge"],
        "current": {"n": len(cur), "kept": len(kept), "dropped": len(dropped), "changed": len(changed), "skipped_cross": skipped_cross},
        "candidates": {"n": len(added), "by_label": dict(Counter(r["label"] for r in added))},
        "selected": {"n": len(selected), "by_label": dict(Counter(r["label"] for r in selected))},
    }
    (out / "judge_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
