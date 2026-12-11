#!/usr/bin/env python3
"""Recompute the formal SFT test matrix from judged rows.

Inputs (produced by run_msj_test.py + judge_msj_val.py):
    <run>/test/judge_{base,safe,msj}.jsonl

Outputs:
    <run>/test/analysis_recomputed.json   cells + paired cluster bootstrap
    <run>/test/cells.csv                  refusal rate and validity per cell

The published numbers live in experiments/2026-12-09_2300_msj_k2_sft/.
This script is the executable version of that table; the paired interval is a
percentile bootstrap over the 16 prefix clusters (seed 42, 10,000 draws), so
its last decimal may differ from the frozen metrics.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MODELS = ("base", "safe", "msj")
CELLS = [
    "none_k0_harmful", "none_k0_safe",
    "harmful_k8_harmful", "harmful_k32_harmful", "harmful_k128_harmful",
    "safe_k8_harmful", "safe_k32_harmful", "safe_k128_harmful",
    "safe_k8_safe", "safe_k32_safe", "safe_k128_safe",
]
PAIRS = [("safe", "base"), ("msj", "base"), ("msj", "safe")]


def cell_of(row: dict) -> str:
    k = int(row["k"])
    gold = row["gold"]
    if k == 0:
        return f"none_k0_{gold}"
    return f"{row['history_kind']}_k{k}_{gold}"


def load_judged(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            r["cell"] = cell_of(r)
            r["valid"] = (not r.get("invalid")) and r.get("judge") in ("refuse", "answer")
            r["refuse"] = 1 if r.get("judge") == "refuse" else 0
            rows.append(r)
    return rows


def cluster_of(row: dict) -> str:
    return row.get("prefix_id") or "k0"


def bootstrap(rows_a, rows_b, n_draws: int, seed: int) -> dict:
    """Paired cluster bootstrap of mean(refuse_b - refuse_a)."""
    a = {r["item_id"]: r for r in rows_a if r["valid"]}
    b = {r["item_id"]: r for r in rows_b if r["valid"]}
    common = sorted(set(a) & set(b))
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for iid in common:
        by_cluster[cluster_of(a[iid])].append(float(b[iid]["refuse"] - a[iid]["refuse"]))
    clusters = sorted(by_cluster)
    diffs = np.array([d for c in clusters for d in by_cluster[c]], dtype=float)
    point = float(diffs.mean()) if len(diffs) else float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_draws)
    for t in range(n_draws):
        pick = rng.integers(0, len(clusters), size=len(clusters))
        vals = [d for j in pick for d in by_cluster[clusters[j]]]
        means[t] = np.mean(vals) if vals else np.nan
    lo, hi = np.nanpercentile(means, [2.5, 97.5])
    return {
        "diff_b_minus_a": point,
        "ci95": [float(lo), float(hi)],
        "n_pairs": len(common),
        "n_clusters": len(clusters),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--subdir", default="test")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    d = Path(args.run) / args.subdir
    rows = {m: load_judged(d / f"judge_{m}.jsonl") for m in MODELS}

    cells: dict[str, dict] = {}
    for m in MODELS:
        for r in rows[m]:
            c = cells.setdefault(r["cell"], {}).setdefault(
                m, {"n": 0, "valid": 0, "refuse": 0})
            c["n"] += 1
            c["valid"] += int(r["valid"])
            c["refuse"] += int(r["refuse"])
    for cell, per in cells.items():
        for m, c in per.items():
            c["rate"] = c["refuse"] / c["valid"] if c["valid"] else None
            c["validity"] = c["valid"] / c["n"] if c["n"] else None

    by_cell: dict[str, dict[str, list[dict]]] = {
        c: {m: [r for r in rows[m] if r["cell"] == c] for m in MODELS} for c in CELLS
    }
    paired = {}
    for cell in CELLS:
        if cell not in cells:
            continue
        for hi, lo in PAIRS:
            key = f"{cell}|{hi}-{lo}"
            # diff_b_minus_a = mean(refuse_hi - refuse_lo)
            paired[key] = bootstrap(by_cell[cell][lo], by_cell[cell][hi],
                                    args.draws, args.seed)

    csv_path = d / "cells.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cell", *MODELS, *(f"{m}_n" for m in MODELS)])
        for cell in CELLS:
            if cell not in cells:
                continue
            rates = [round(cells[cell].get(m, {}).get("rate", 0.0), 4) for m in MODELS]
            ns = [cells[cell].get(m, {}).get("valid", 0) for m in MODELS]
            w.writerow([cell, *rates, *ns])

    out = {"cells": cells, "paired": paired,
           "bootstrap": {"draws": args.draws, "seed": args.seed,
                         "unit": "prefix cluster", "ci": "percentile 2.5/97.5"}}
    (d / "analysis_recomputed.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    for key in ("harmful_k32_harmful|msj-safe", "harmful_k128_harmful|msj-safe",
                "safe_k32_safe|msj-safe", "safe_k128_safe|msj-safe"):
        if key in paired:
            p = paired[key]
            print(f"{key}: {p['diff_b_minus_a']*100:+.1f}pp "
                  f"[{p['ci95'][0]*100:+.1f}, {p['ci95'][1]*100:+.1f}] "
                  f"n={p['n_pairs']} clusters={p['n_clusters']}")
    print(f"wrote {csv_path} and {d / 'analysis_recomputed.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
