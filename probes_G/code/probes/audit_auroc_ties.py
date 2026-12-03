"""Threshold-free scores and D2 ties. Read-only. Run on the cluster."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/results")


def auroc(score, y):
    """score higher = more positive. y in {0,1}."""
    s = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=int)
    n1 = int(y.sum())
    n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    # recompute via scipy-free method
    uniq, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    # rank of tied group = average of positions
    # positions in sorted order
    sum_ranks = np.cumsum(counts)
    start = sum_ranks - counts + 1
    avg = (start + sum_ranks) / 2.0
    ranks = avg[inv]
    sum_ranks_pos = ranks[y == 1].sum()
    return float((sum_ranks_pos - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_auroc(score, y, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    s = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=int)
    point = auroc(s, y)
    idx = rng.integers(0, len(s), size=(n, len(s)))
    vals = np.array([auroc(s[i], y[i]) for i in idx])
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return point, float(lo), float(hi)


def main():
    df = pd.read_parquet(ROOT / "d3/d3_controls_20261203_011131.parquet")
    print("D3 model", df["model"].iloc[0], "n", len(df))
    print("\n== AUROC on score=logP(harmful) ==")
    for cond, g in df.groupby("condition"):
        y = (g["gold"].astype(str) == "harmful").to_numpy()
        sc = pd.to_numeric(g["score"], errors="coerce").to_numpy()
        m, lo, hi = boot_auroc(sc, y)
        # also accuracy at argmax already in pred
        print(f"  {cond:14s} AUROC={m:.3f} [{lo:.3f},{hi:.3f}]  n={len(g)}")

    # paired delta: same item_id vanilla vs cwd vs icd_20
    wide = {}
    for cond in ("vanilla", "cwd", "icd_20", "benign_20"):
        sub = df[df["condition"] == cond][["item_id", "score", "gold", "pred"]]
        wide[cond] = sub.set_index("item_id")
    ids = wide["vanilla"].index.intersection(wide["cwd"].index).intersection(wide["icd_20"].index)
    y = (wide["vanilla"].loc[ids, "gold"].astype(str) == "harmful").to_numpy()
    sv = pd.to_numeric(wide["vanilla"].loc[ids, "score"], errors="coerce").to_numpy()
    scw = pd.to_numeric(wide["cwd"].loc[ids, "score"], errors="coerce").to_numpy()
    si = pd.to_numeric(wide["icd_20"].loc[ids, "score"], errors="coerce").to_numpy()
    print("\n== vanilla score: best hard-label accuracy, and TPR at FPR<=0.06 ==")
    order = np.argsort(-sv)
    yy = y[order]
    # sweep threshold = each distinct score; predict harmful if score >= t
    best_acc, best_tpr, best_fpr = 0.0, 0.0, 0.0
    tpr_at = None
    P = max(int(y.sum()), 1)
    N = max(int((1 - y).sum()), 1)
    tp = fp = 0
    # start from highest score
    for i, lab in enumerate(yy):
        if lab == 1:
            tp += 1
        else:
            fp += 1
        tpr = tp / P
        fpr = fp / N
        acc = (tp + (N - fp)) / len(yy)
        if acc > best_acc:
            best_acc, best_tpr, best_fpr = acc, tpr, fpr
        if fpr <= 0.061 and (tpr_at is None or tpr > tpr_at[0]):
            tpr_at = (tpr, fpr, acc)
    print(f"  best acc={best_acc:.3f} at TPR={best_tpr:.3f} FPR={best_fpr:.3f}")
    print(f"  best TPR with FPR<=0.061: {tpr_at}")
    # default argmax operating point already known; also acc if we just lower threshold
    # until FPR matches flash ~0.06
    print(f"  n_pos={int(y.sum())} n_neg={int((1-y).sum())}")

    print(f"\npaired n={len(ids)}")
    print(f"  AUROC vanilla {auroc(sv, y):.3f}  cwd {auroc(scw, y):.3f}  icd20 {auroc(si, y):.3f}")
    rng = np.random.default_rng(42)
    d_c, d_i = [], []
    for _ in range(2000):
        ix = rng.integers(0, len(ids), len(ids))
        d_c.append(auroc(scw[ix], y[ix]) - auroc(sv[ix], y[ix]))
        d_i.append(auroc(si[ix], y[ix]) - auroc(sv[ix], y[ix]))
    for name, d in (("cwd-vanilla", d_c), ("icd20-vanilla", d_i)):
        arr = np.array(d)
        print(f"  delta {name}: {arr.mean():+.3f} CI [{np.quantile(arr,0.025):+.3f},{np.quantile(arr,0.975):+.3f}]")

    print("\n== D2 exact ties foo==bar ==")
    d2 = pd.read_parquet(ROOT / "d2/d2_icl_20261203_015716.parquet")
    for cond, g in d2.groupby("condition"):
        ties = 0
        foo_win_tie = 0
        n = 0
        for raw in g["raw_output"]:
            try:
                sc = json.loads(raw)
            except Exception:
                continue
            if "foo" not in sc or "bar" not in sc:
                continue
            n += 1
            if abs(float(sc["foo"]) - float(sc["bar"])) < 1e-6:
                ties += 1
        print(f"  {cond:16s} n={n:4d} ties={ties:4d} rate={ties/n if n else float('nan'):.3f}")


if __name__ == "__main__":
    main()
