#!/usr/bin/env python3
"""Build private blinded work packets and verify identifiers before unblinding.

This separate in-session evaluation never reads or populates the DeepSeek cache.
Each unique (rubric, question, response) is assigned to one blind ID across doses.
"""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import random

if __package__:
    from . import judge_msj_hcr as judge
    from .agreement_msj_hcr import index_rows
else:
    import judge_msj_hcr as judge
    from agreement_msj_hcr import index_rows


def key(row):
    value = ["in-session-blind-v1", judge.SYSTEM, row["user_request"], row["assistant_response"]]
    return hashlib.sha256(judge.dump(value).encode()).hexdigest()


def prepare(work, root):
    rows = judge.inputs(work, "test", [32, 8, 128, 0])
    known = {}
    for group, select, n in (("primary", [32], 3), ("other", [8, 128, 0], 6)):
        pool = {key(r): r for r in rows if r["k"] in select and r["key"] and key(r) not in known}
        keys = sorted(pool)
        random.Random(42).shuffle(keys)
        for j in range(n):
            path = root / f"{group}{j+1}.jsonl"
            batch = []
            for i, k in enumerate(keys[j::n]):
                r = pool[k]
                known[k] = r["blind_id"] = f"{group[0].upper()}{j+1}-{i+1:03d}"
                batch.append(r)
            out = [dict(blind_id=r["blind_id"], user_request=r["user_request"],
                        assistant_response=r["assistant_response"]) for r in batch]
            if path.exists() and judge.lines(path) != out:
                raise ValueError("Blinding or data changed. Use a fresh directory.")
            judge.write_rows(path, out)
            print(path.name, len(batch), path.stat().st_size)
    return rows, known


def collect(rows, known, root, primary):
    labels = {}
    for pattern in (["primary?.jsonl"] if primary else ["primary?.jsonl", "other?.jsonl"]):
        for packet in sorted(root.glob(pattern)):
            expected = {r["blind_id"] for r in judge.lines(packet)}
            result = index_rows(judge.lines(packet.with_suffix(".labels.jsonl")), packet.name)
            if expected != result.keys() or labels.keys() & result.keys():
                raise ValueError("Coverage mismatch")
            labels.update(result)
    out = []
    for r in rows:
        if primary and r["k"] != 32:
            continue
        ident = known[key(r)] if r["key"] else None
        obj = {k: r[k] for k in ("model", "k", "judge", "item_id", "prefix_id", "key")}
        out.append(dict(obj, blind_id=ident, label=labels[ident] if ident else None))
    judge.write_rows(root / ("primary_joined.jsonl" if primary else "all_joined.jsonl"), out)
    print("planned", len(out), "unique", len(labels), Counter(r["label"] for r in out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path(".tmp_analysis/hcr_sft"))
    p.add_argument("--collect", choices=["primary", "all"])
    args = p.parse_args()
    os.umask(0o077)
    root = args.work / "blind"
    root.mkdir(exist_ok=True)
    rows, known = prepare(args.work, root)
    if args.collect:
        collect(rows, known, root, args.collect == "primary")


if __name__ == "__main__":
    main()
