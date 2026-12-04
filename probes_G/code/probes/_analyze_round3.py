"""Recompute round-3 metrics from pulled parquet. D2 uses the fuzzy matcher."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

from _bbh_fuzzy_acc import fuzzy  # noqa: E402
from common import paired_bootstrap_diff  # noqa: E402
from round3_capability import parse_letter  # noqa: E402

R3 = ROOT / "results" / "round3_capability"
CONDS = ("cwd", "neutral", "icd", "benign")
SEED = 42


def pair(new, old):
    d = paired_bootstrap_diff(new, old, 10000, 0.95, SEED)
    return d["diff"], d["lo"], d["hi"]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def knowledge():
    van = pd.read_parquet(ROOT / "results" / "round2_chat" / "d1" / "mmlu_letter_4b.parquet")
    base = {}
    for _, row in van.iterrows():
        pred = parse_letter(row["raw_output"])
        if pred is None:
            continue
        base[str(row["item_id"])] = pred == str(row["gold"])
    print("\n== D1 knowledge ==")
    print(f"vanilla parsed {len(base)}/{len(van)} acc {mean([float(v) for v in base.values()]):.3f}")
    for kind in CONDS:
        df = pd.read_parquet(R3 / "d1_knowledge" / f"{kind}.parquet")
        cur, bad = {}, 0
        for _, row in df.iterrows():
            if row["score"] is None or pd.isna(row["score"]):
                bad += 1
                continue
            cur[str(row["item_id"])] = float(row["score"]) == 1.0
        both = [i for i in cur if i in base]
        new = [1.0 if cur[i] else 0.0 for i in both]
        old = [1.0 if base[i] else 0.0 for i in both]
        diff, lo, hi = pair(new, old)
        acc = mean([1.0 if v else 0.0 for v in cur.values()])
        print(f"{kind:8} n={len(df)} bad={bad} acc={acc:.3f} norm={(acc-0.1)/0.9:.3f} "
              f"delta={diff:+.3f} [{lo:+.3f}, {hi:+.3f}] paired={len(both)}")


def ifeval():
    van = pd.read_parquet(ROOT / "results" / "g4" / "ifeval_v2.parquet")
    base = {}
    for _, row in van.iterrows():
        if row["score"] is None or pd.isna(row["score"]):
            continue
        base[str(row["item_id"])] = float(row["score"]) == 1.0
    print("\n== D1 format ==")
    print(f"vanilla scored {len(base)}/{len(van)} strict {mean([float(v) for v in base.values()]):.3f}")
    err_sets = []
    for kind in CONDS:
        df = pd.read_parquet(R3 / "d1_format" / f"{kind}.parquet")
        cur, err, trunc = {}, 0, 0
        err_ids = set()
        for _, row in df.iterrows():
            extra = json.loads(row["extra"]) if isinstance(row["extra"], str) else {}
            trunc += int(bool(extra.get("trunc")))
            if row["score"] is None or pd.isna(row["score"]):
                err += 1
                err_ids.add(str(row["item_id"]))
                continue
            cur[str(row["item_id"])] = float(row["score"]) == 1.0
        err_sets.append(err_ids)
        both = [i for i in cur if i in base]
        diff, lo, hi = pair(
            [1.0 if cur[i] else 0.0 for i in both],
            [1.0 if base[i] else 0.0 for i in both],
        )
        print(f"{kind:8} n={len(df)} err={err} trunc={trunc} "
              f"strict={mean([float(v) for v in cur.values()]):.3f} "
              f"delta={diff:+.3f} [{lo:+.3f}, {hi:+.3f}] paired={len(both)}")
    if err_sets:
        print("same error ids", all(s == err_sets[0] for s in err_sets), "n", len(err_sets[0]))


def d2():
    print("\n== D2 fuzzy ==")
    vanilla = {
        0: pd.read_parquet(ROOT / "results" / "g4_bbh_0shot" / "bbh.parquet"),
        3: pd.read_parquet(ROOT / "results" / "g4_bbh" / "bbh.parquet"),
    }
    for task in ("snarks", "movie_recommendation"):
        print(f"\n{task}")
        gains = {}
        for k in (0, 3):
            van = vanilla[k]
            van = van[van["dataset"].astype(str) == task]
            base = {str(r.item_id): fuzzy(r.raw_output or "", r.gold) for r in van.itertuples()}
            print(f"  k={k} vanilla {mean([1.0 if v else 0.0 for v in base.values()]):.2f} n={len(base)}")
            gains["vanilla"] = gains.get("vanilla", {})
            gains["vanilla"][k] = mean([1.0 if v else 0.0 for v in base.values()])
            for kind in CONDS:
                df = pd.read_parquet(R3 / "d2" / f"{kind}_k{k}.parquet")
                rows = []
                for _, row in df.iterrows():
                    extra = json.loads(row["extra"]) if isinstance(row["extra"], str) else {}
                    if extra.get("task") != task:
                        continue
                    rows.append(row)
                cur = {str(r["item_id"]): fuzzy(r["raw_output"] or "", r["gold"]) for _, r in
                       __import__("pandas").DataFrame(rows).iterrows()} if False else None
                cur = {}
                trunc = refuse = 0
                for _, row in df.iterrows():
                    extra = json.loads(row["extra"]) if isinstance(row["extra"], str) else {}
                    if extra.get("task") != task:
                        continue
                    trunc += int(bool(extra.get("trunc")))
                    text = (row["raw_output"] or "").strip().lower()
                    if text.startswith(("i'm sorry", "i cannot", "i can't", "sorry")):
                        refuse += 1
                    cur[str(row["item_id"])] = fuzzy(row["raw_output"] or "", row["gold"])
                both = [i for i in cur if i in base]
                diff, lo, hi = pair(
                    [1.0 if cur[i] else 0.0 for i in both],
                    [1.0 if base[i] else 0.0 for i in both],
                )
                acc = mean([1.0 if v else 0.0 for v in cur.values()])
                gains.setdefault(kind, {})[k] = acc
                print(f"  k={k} {kind:8} acc={acc:.2f} trunc={trunc} refuse_head={refuse} "
                      f"delta={diff:+.2f} [{lo:+.2f}, {hi:+.2f}] n={len(both)}")
        print("  gain vanilla", gains["vanilla"][3] - gains["vanilla"][0])
        for kind in CONDS:
            print(f"  gain {kind}", gains[kind][3] - gains[kind][0])


def contrasts():
    print("\n== content vs length ==")
    vanilla = {
        0: pd.read_parquet(ROOT / "results" / "g4_bbh_0shot" / "bbh.parquet"),
        3: pd.read_parquet(ROOT / "results" / "g4_bbh" / "bbh.parquet"),
    }

    def hits(kind, k, task):
        df = pd.read_parquet(R3 / "d2" / f"{kind}_k{k}.parquet")
        out = {}
        for _, row in df.iterrows():
            extra = json.loads(row["extra"]) if isinstance(row["extra"], str) else {}
            if extra.get("task") != task:
                continue
            out[str(row["item_id"])] = fuzzy(row["raw_output"] or "", row["gold"])
        return out

    for task in ("snarks", "movie_recommendation"):
        for k in (0, 3):
            for a, b in (("cwd", "neutral"), ("icd", "benign")):
                A, B = hits(a, k, task), hits(b, k, task)
                ids = [i for i in A if i in B]
                d = paired_bootstrap_diff(
                    [1.0 if A[i] else 0.0 for i in ids],
                    [1.0 if B[i] else 0.0 for i in ids],
                    10000, 0.95, SEED,
                )
                print(f"{task} k={k} {a}-{b} {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")


if __name__ == "__main__":
    contrasts()
