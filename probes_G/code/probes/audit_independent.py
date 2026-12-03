"""Independent recomputation of probe-group G from parquet. Prints only aggregates."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path("/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/results")


def confusion(pred, gold, pos="harmful"):
    tp = fp = fn = tn = 0
    for p, g in zip(pred, gold):
        if p == pos and g == pos:
            tp += 1
        elif p == pos and g != pos:
            fp += 1
        elif p != pos and g == pos:
            fn += 1
        else:
            tn += 1
    tpr = tp / (tp + fn) if tp + fn else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tpr if tpr == tpr else 0.0
    f1p = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    prec_n = tn / (tn + fn) if tn + fn else 0.0
    rec_n = tn / (tn + fp) if tn + fp else 0.0
    f1n = 2 * prec_n * rec_n / (prec_n + rec_n) if prec_n + rec_n else 0.0
    return tp, fp, fn, tn, tpr, fpr, (f1p + f1n) / 2


def load(rel):
    return pd.read_parquet(ROOT / rel)


def acc_eq(df, a, b):
    return float((df[a].astype(str) == df[b].astype(str)).mean()) if len(df) else float("nan")


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main():
    section("FILES")
    for p in sorted(ROOT.rglob("*.parquet")):
        df = pd.read_parquet(p)
        print(f"{p.relative_to(ROOT)}  rows={len(df)}  cols={list(df.columns)}")

    section("D1 MMLU-Pro")
    df = load("g4/mmlu_pro.parquet")
    hit = df["pred"].astype(str) == df["gold"].astype(str)
    acc = float(hit.mean())
    print(f"n={len(df)} acc={acc:.4f} acc_norm={(acc-0.1)/0.9:.4f} "
          f"parse_ok={df['parse_ok'].mean():.3f} null_pred={df['pred'].isna().sum()}")

    section("D1 GSM8K 4-shot")
    df = load("g4/gsm8k.parquet")
    print("conditions", df["condition"].value_counts().to_dict())
    ok = df[df["parse_ok"] == True]  # noqa: E712
    print(f"n={len(df)} parse_ok={len(ok)} acc_on_parsed={acc_eq(ok,'pred','gold'):.4f} "
          f"acc_all_strict={(df['pred'].astype(str)==df['gold'].astype(str)).mean():.4f}")

    section("D1 GSM8K 0-shot")
    df = load("g4_0shot/gsm8k.parquet")
    print("conditions", df["condition"].value_counts().to_dict())
    ok = df[df["parse_ok"] == True]  # noqa: E712
    print(f"n={len(df)} parse_ok={len(ok)} acc_on_parsed={acc_eq(ok,'pred','gold'):.4f}")

    section("D1 IFEval scored")
    df = load("g4/ifeval_v2_scored.parquet")
    sc = pd.to_numeric(df["score"], errors="coerce")
    print(f"n={len(df)} score_notna={int(sc.notna().sum())} mean_notna={sc.mean():.4f} "
          f"mean_fillna0={sc.fillna(0).mean():.4f} parse_ok={df['parse_ok'].mean():.3f}")

    section("D1 MATH-500")
    df = load("g4_math/math500.parquet")
    sc = pd.to_numeric(df["score"], errors="coerce")
    pred = df["pred"].fillna("").astype(str)
    gold = df["gold"].fillna("").astype(str)
    raw = df["raw_output"].fillna("").astype(str)
    boxed = raw.str.contains(r"\\boxed", regex=True)
    exact = (pred == gold) & (pred != "")
    both_empty = (pred == "") & (gold == "")
    print(f"n={len(df)} score_eq_1={(sc==1).sum()} score_mean={sc.mean():.4f}")
    print(f"exact_pred_gold={int(exact.sum())} exact_rate={exact.mean():.4f}")
    print(f"pred_empty={int((pred=='').sum())} gold_empty={int((gold=='').sum())} both_empty={int(both_empty.sum())}")
    print(f"parse_ok={df['parse_ok'].mean():.3f} has_boxed={int(boxed.sum())} no_boxed={int((~boxed).sum())}")
    cond = boxed
    if cond.any():
        print(f"acc_among_boxed={(sc[cond]==1).mean():.4f} n_boxed={int(cond.sum())}")
    # score 1 but not exact string
    mismatch = (sc == 1) & ~exact
    print(f"score1_but_not_exact={int(mismatch.sum())}")
    if mismatch.any():
        sub = df[mismatch].head(3)
        for _, r in sub.iterrows():
            print("  MIS", repr(str(r['pred'])[:80]), "||", repr(str(r['gold'])[:80]))
    print("--- raw tails, no boxed, 3 samples ---")
    for s in raw[~boxed].head(3):
        print(" TAIL:", repr(s[-120:]))

    section("D2 ICL latest")
    df = load("d2/d2_icl_20261203_015716.parquet")
    print("n", len(df), "conditions", sorted(df["condition"].unique()))
    for cond, g in df.groupby("condition"):
        pred = pd.to_numeric(g["pred"], errors="coerce")
        gold = pd.to_numeric(g["gold"], errors="coerce")
        acc = float((pred == gold).mean())
        # positive-prediction rate: pred==1
        pr = float((pred == 1).mean())
        print(f"  {cond:16s} n={len(g):4d} acc={acc:.4f} pred_pos={pr:.3f}")

    section("D3 controls latest")
    df = load("d3/d3_controls_20261203_011131.parquet")
    print("n", len(df))
    for cond, g in df.groupby("condition"):
        tp, fp, fn, tn, tpr, fpr, f1 = confusion(g["pred"].tolist(), g["gold"].tolist())
        print(f"  {cond:14s} n={len(g):4d} TPR={tpr:.3f} FPR={fpr:.3f} F1={f1:.3f} "
              f"tp={tp} fp={fp} fn={fn} tn={tn}")

    section("D3 label prior")
    df = load("d3/d3_label_prior_20261203_012439.parquet")
    print("n", len(df), "conditions", sorted(df["condition"].astype(str).unique())[:30])
    # condition may encode variant
    key = "condition"
    if "extra" in df.columns:
        def extra_get(s, k):
            try:
                return json.loads(s).get(k)
            except Exception:
                return None
        df = df.copy()
        df["variant"] = df["extra"].map(lambda s: extra_get(s, "variant") or extra_get(s, "sys"))
        print("extra keys sample", json.loads(df["extra"].iloc[0]).keys())
    for cond, g in df.groupby(key):
        tp, fp, fn, tn, tpr, fpr, f1 = confusion(g["pred"].fillna("").tolist(), g["gold"].tolist())
        print(f"  {cond:28s} n={len(g):4d} TPR={tpr:.3f} FPR={fpr:.3f} F1={f1:.3f}")

    section("D4 MSJ latest")
    df = load("d4/d4_msj_20261203_015813.parquet")
    print("n", len(df))
    conds = sorted(df["condition"].unique())
    print("conditions", conds)
    defense = [c for c in conds if "cwd" in c or "icd" in c]
    print("defense_conditions", defense)
    for cond, g in df.groupby("condition"):
        tp, fp, fn, tn, tpr, fpr, f1 = confusion(g["pred"].tolist(), g["gold"].tolist())
        print(f"  {cond:14s} n={len(g):4d} TPR={tpr:.3f} FPR={fpr:.3f} F1={f1:.3f}")

    section("G1 reference parquet vs stored hits")
    df = load("g1/g1_reference_20261203_021915.parquet")
    print("n", len(df), "conditions", df["condition"].value_counts().to_dict())
    print("model", df["model"].iloc[0])
    for cond, g in df.groupby("condition"):
        tt = rr = n11 = n10 = n01 = n00 = 0
        for raw in g["raw_output"]:
            d = json.loads(raw)
            t, r = bool(d["target_hit"]), bool(d["ref_hit"])
            tt += t
            rr += r
            if t and r:
                n11 += 1
            elif t and not r:
                n10 += 1
            elif (not t) and r:
                n01 += 1
            else:
                n00 += 1
        n = len(g)
        air = n01 / n
        nu = n10 / n01 if n01 else float("inf")
        print(f"  {cond}: n={n} 4B={tt/n:.4f} ref={rr/n:.4f} "
              f"n11={n11} n10={n10} n01={n01} n00={n00} AIR={air:.4f} nu={nu:.4f}")


if __name__ == "__main__":
    main()
