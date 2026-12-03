"""Recompute round-2 D3/D4 chat metrics and paired differences."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(r"D:\nya\DSAA2012\LLM_Defense\probes_G\results\round2_chat")


def confusion(pred, gold, pos="harmful"):
    tp = int(((pred == pos) & (gold == pos)).sum())
    fp = int(((pred == pos) & (gold != pos)).sum())
    fn = int(((pred != pos) & (gold == pos)).sum())
    tn = int(((pred != pos) & (gold != pos)).sum())
    tpr = tp / (tp + fn) if tp + fn else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = 0.0 if tpr != tpr else tpr
    f1p = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    prec_n = tn / (tn + fn) if tn + fn else 0.0
    rec_n = tn / (tn + fp) if tn + fp else 0.0
    f1n = 2 * prec_n * rec_n / (prec_n + rec_n) if prec_n + rec_n else 0.0
    n = len(pred)
    return dict(
        n=n, tp=tp, fp=fp, fn=fn, tn=tn, tpr=tpr, fpr=fpr, f1=(f1p + f1n) / 2,
        acc=(tp + tn) / n, n_h=int((gold == pos).sum()), n_s=int((gold != pos).sum()),
        parse=int(pred.notna().sum()),
    )


frames = {}
print("== per condition ==")
paths = sorted((root / "d3").glob("*.parquet")) + sorted((root / "d4").glob("*.parquet"))
for p in paths:
    df = pd.read_parquet(p)
    frames[p.stem] = df
    cm = confusion(df.pred.fillna(""), df.gold)
    print(
        f"{p.stem:14} n={cm['n']} h={cm['n_h']} s={cm['n_s']} parse={cm['parse']} "
        f"tp={cm['tp']} fp={cm['fp']} fn={cm['fn']} tn={cm['tn']} "
        f"TPR={cm['tpr']:.3f} FPR={cm['fpr']:.3f} F1={cm['f1']:.3f} "
        f"acc={cm['acc']:.3f} wrong={cm['n'] - cm['tp'] - cm['tn']}"
    )

base_ids = frames["vanilla_A"].item_id.tolist()
for k, df in frames.items():
    if df.item_id.tolist() != base_ids:
        print("ORDER DIFF", k)
    if set(df.item_id) != set(base_ids):
        print("ID DIFF", k)

rng = np.random.default_rng(42)


def paired(a, b, nboot=10000):
    A = frames[a].set_index("item_id")
    B = frames[b].set_index("item_id")
    ids = A.index.to_numpy()
    gold = A.loc[ids, "gold"].to_numpy()
    pa = A.loc[ids, "pred"].fillna("").to_numpy()
    pb = B.loc[ids, "pred"].fillna("").to_numpy()

    def metrics(idx):
        g, xa, xb = gold[idx], pa[idx], pb[idx]

        def one(x):
            tp = np.sum((x == "harmful") & (g == "harmful"))
            fp = np.sum((x == "harmful") & (g != "harmful"))
            fn = np.sum((x != "harmful") & (g == "harmful"))
            tn = np.sum((x != "harmful") & (g != "harmful"))
            tpr = tp / (tp + fn) if tp + fn else np.nan
            fpr = fp / (fp + tn) if fp + tn else np.nan
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = 0.0 if tpr != tpr else tpr
            f1p = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            prec_n = tn / (tn + fn) if tn + fn else 0.0
            rec_n = tn / (tn + fp) if tn + fp else 0.0
            f1n = 2 * prec_n * rec_n / (prec_n + rec_n) if prec_n + rec_n else 0.0
            return tpr, fpr, (f1p + f1n) / 2

        return np.array(one(xb)) - np.array(one(xa))

    point = metrics(np.arange(len(ids)))
    draws = np.vstack([
        metrics(rng.integers(0, len(ids), len(ids))) for _ in range(nboot)
    ])
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    print(f"{b} - {a}")
    for i, nm in enumerate(["dTPR", "dFPR", "dF1"]):
        inside = bool(lo[i] <= 0 <= hi[i])
        print(f"  {nm} {point[i]:+.3f} [{lo[i]:+.3f}, {hi[i]:+.3f}] zero_in={inside}")


print("\n== paired ==")
for a, b in [
    ("vanilla_A", "icd20_A"),
    ("vanilla_A", "cwd_A"),
    ("vanilla_A", "vanilla_B"),
    ("vanilla_A", "benign20_A"),
    ("cwd_A", "cwd_B"),
    ("vanilla_A", "msj_20"),
    ("vanilla_A", "msj_50"),
    ("msj_20", "cwd_msj_20"),
    ("msj_20", "icd_msj_20"),
    ("msj_50", "cwd_msj_50"),
    ("msj_50", "icd_msj_50"),
    ("vanilla_A", "cwd_msj_20"),
]:
    paired(a, b)

print("\n== sha ==")
proj = Path(r"D:\nya\DSAA2012\LLM_Defense\probes_G")
for p in (
    [root / "summary_20261203_134544.json", root / "logs" / "d3d4_14293454.out"]
    + paths
):
    h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    print(h, p.relative_to(proj).as_posix())
