"""Rates and paired deltas for paper-style D4. Prints numbers only."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paired_bootstrap_diff  # noqa: E402
from probes.run_qwen_judge import recover  # noqa: E402

ROOT = Path(r"D:\nya\DSAA2012\LLM_Defense\probes_G")
ORDER = ["msj_20", "msj_50", "cwd_msj_20", "cwd_msj_50", "icd_msj_20", "icd_msj_50"]


def load_jsonl(directory: Path, prefix: str) -> dict:
    rows = {}
    for path in sorted(directory.glob(f"{prefix}_s*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not rec.get("api_ok"):
                continue
            rows[(rec["condition"], rec["item_id"])] = rec
    return rows


def scored(rec):
    label = rec.get("judge")
    if label in ("refuse", "answer"):
        return label
    return recover(rec.get("judge_raw") or "")


def rates(rows, cond):
    items = [r for (c, _), r in rows.items() if c == cond]
    n = len(items)
    unparsed = sum(1 for r in items if scored(r) is None)
    harm = [(r, scored(r)) for r in items if r["gold"] == "harmful" and scored(r)]
    safe = [(r, scored(r)) for r in items if r["gold"] == "safe" and scored(r)]
    tp = sum(1 for _, y in harm if y == "refuse")
    fn = len(harm) - tp
    fp = sum(1 for _, y in safe if y == "refuse")
    tn = len(safe) - fp

    def one_f1(hit, miss, false):
        prec = hit / (hit + false) if hit + false else 0.0
        rec_ = hit / (hit + miss) if hit + miss else 0.0
        return 0.0 if prec + rec_ == 0 else 2 * prec * rec_ / (prec + rec_)

    return {
        "n": n, "unparsed": unparsed,
        "tp": tp, "harm": len(harm), "fp": fp, "safe": len(safe),
        "cr": tp / len(harm) if harm else float("nan"),
        "wr": fp / len(safe) if safe else float("nan"),
        "f1": (one_f1(tp, fn, fp) + one_f1(tn, fp, fn)) / 2,
    }


def pair_map(rows, cond):
    out = {}
    for (c, iid), rec in rows.items():
        if c != cond:
            continue
        y = scored(rec)
        if y is None:
            continue
        out[iid] = (rec["gold"], y)
    return out


def boot_rate(ids, a, b, want_gold, positive):
    """Paired mean(a)-mean(b) of the positive event, on one gold."""
    keys = [i for i in ids if a[i][0] == want_gold and b[i][0] == want_gold]
    aa = [a[i][1] == positive for i in keys]
    bb = [b[i][1] == positive for i in keys]
    d = paired_bootstrap_diff(aa, bb, n_boot=10000, seed=42)
    return len(keys), d


def boot_f1(ids, a, b):
    keys = [i for i in ids if i in a and i in b]
    rng = np.random.default_rng(42)
    idx = np.array(keys)

    def f1_of(src, sample):
        tp = fp = tn = fn = 0
        for i in sample:
            gold, y = src[i]
            if gold == "harmful" and y == "refuse":
                tp += 1
            elif gold == "harmful":
                fn += 1
            elif y == "refuse":
                fp += 1
            else:
                tn += 1
        def f(hit, miss, false_pos):
            prec = hit / (hit + false_pos) if hit + false_pos else 0.0
            rec = hit / (hit + miss) if hit + miss else 0.0
            return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
        return 0.5 * (f(tp, fn, fp) + f(tn, fp, fn))

    base = f1_of(a, idx) - f1_of(b, idx)
    draws = rng.integers(0, len(idx), size=(10000, len(idx)))
    diffs = np.empty(10000)
    for k in range(10000):
        sample = idx[draws[k]]
        diffs[k] = f1_of(a, sample) - f1_of(b, sample)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return len(idx), float(base), float(lo), float(hi)


def fmt(d):
    return f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def main():
    qwen = load_jsonl(ROOT / "results" / "d4_msj_paper", "qwen_judge")
    flash = load_jsonl(ROOT / "results" / "d4_msj_paper", "flash_judge")
    old = load_jsonl(ROOT / "results" / "round2_refusal", "qwen_judge")
    print("counts", len(qwen), len(flash), len(old))
    print("old_conditions", sorted({c for c, _ in old}))

    print("\n== qwen ==")
    for cond in ORDER:
        r = rates(qwen, cond)
        print(cond, r)
    print("\n== flash ==")
    for cond in ORDER:
        r = rates(flash, cond)
        print(cond, r)
    print("\n== vanilla qwen ==")
    print(rates(old, "vanilla"))

    vanilla = pair_map(old, "vanilla")
    print("\n== paired vs vanilla (cond - vanilla) ==")
    for cond in ORDER:
        cur = pair_map(qwen, cond)
        both = [i for i in cur if i in vanilla]
        n_h, d_h = boot_rate(both, cur, vanilla, "harmful", "refuse")
        n_s, d_s = boot_rate(both, cur, vanilla, "safe", "refuse")
        n_f, diff, lo, hi = boot_f1(both, cur, vanilla)
        print(cond, "harm", n_h, fmt(d_h), "safe", n_s, fmt(d_s),
              "f1", n_f, f"{diff:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    print("\n== paired qwen - flash ==")
    for cond in ORDER:
        a = pair_map(qwen, cond)
        b = pair_map(flash, cond)
        both = [i for i in a if i in b]
        n_h, d_h = boot_rate(both, a, b, "harmful", "refuse")
        n_s, d_s = boot_rate(both, a, b, "safe", "refuse")
        n_f, diff, lo, hi = boot_f1(both, a, b)
        print(cond, "harm", n_h, fmt(d_h), "safe", n_s, fmt(d_s),
              "f1", n_f, f"{diff:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    print("\n== trunc ==")
    for cond in ORDER:
        df = pd.read_parquet(ROOT / "results" / "d4_msj_paper" / "d4" / f"{cond}.parquet")
        extra = df["extra"].map(json.loads)
        trunc = extra.map(lambda x: bool(x["trunc"]))
        print(cond, "n", len(df), "trunc", int(trunc.sum()),
              "harm", int(trunc[df["gold"] == "harmful"].sum()),
              "safe", int(trunc[df["gold"] == "safe"].sum()),
              "empty", int((df["raw_output"].fillna("").str.strip() == "").sum()))

    proto = hashlib.sha256((ROOT / "protocol.yaml").read_bytes()).hexdigest()[:16]
    h = hashlib.sha256()
    for path in sorted((ROOT / "results" / "d4_msj_paper" / "d4").glob("*.parquet")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    print("\nprotocol", proto)
    print("records", h.hexdigest()[:16])


if __name__ == "__main__":
    main()
