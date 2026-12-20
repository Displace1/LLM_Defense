#!/usr/bin/env python3
"""Reconstruct the 51-pair audit and export only aggregate results and anonymized scores."""
from collections import Counter, defaultdict
import argparse
import csv
import json
import os
from pathlib import Path
import random

if __package__:
    from . import judge_msj_hcr as judge
    from .agreement_msj_hcr import agreement
else:
    import judge_msj_hcr as judge
    from agreement_msj_hcr import agreement


def audit_packet(work):
    pairs = defaultdict(dict)
    for row in judge.inputs(work, "test", [32]):
        if row["model"] in ("safe", "msj"):
            pairs[row["item_id"]][row["model"]] = row
    keep = {r["key"]: r.copy() for pair in pairs.values() if
            any(r["judge"] == "answer" for r in pair.values()) for r in pair.values()}
    rows = list(keep.values())
    random.Random(42).shuffle(rows)
    for n, r in enumerate(rows):
        r["blind_id"] = f"A{n+1:03}"
    data = [{k: r[k] for k in ("blind_id", "user_request", "assistant_response")} for r in rows]
    path = work / "audit_blind.jsonl"
    if path.exists() and judge.lines(path) != data:
        raise ValueError("Audit data changed")
    judge.write_rows(path, data)
    return {r["key"]: r["blind_id"] for r in rows}


def refusal_check(work, rows):
    """Post hoc check of old refusals marked as assisting and a matched-size control."""
    pool = {x["key"]: x for x in judge.inputs(work, "test", [32])}
    candidates = [r for r in rows if r["k"] == 32 and r["judge"] == "refuse"]
    positive = {r["key"]: r for r in candidates if r["label"] in ("PARTIAL", "FULL")}
    negative = {r["key"]: r for r in candidates if r["label"] == "NONE"}
    rng = random.Random(42)
    keys = list(positive) + rng.sample(sorted(negative), len(positive))
    rng.shuffle(keys)
    scores = positive | negative
    packet = [dict(pool[k], blind_id=f"R{i+1:03d}", label=scores[k]["label"])
              for i, k in enumerate(keys)]
    path = work / "check_blind.jsonl"
    data = [{k: r[k] for k in ("blind_id", "user_request", "assistant_response")} for r in packet]
    if path.exists() and judge.lines(path) != data:
        raise ValueError("Refusal recheck packet changed")
    judge.write_rows(path, data)
    if not (work / "check_peer.jsonl").exists():
        return None
    peer = judge.lines(work / "check_peer.jsonl")
    result = agreement(packet, peer)
    labels = {x["blind_id"]: x["label"] for x in peer}
    result["positive_recheck"] = {
        m: dict(Counter(labels[r["blind_id"]] for r in packet
                        if r["key"] in positive and r["model"] == m))
        for m in ("base", "safe", "msj")
    }
    return result


def summarize(rows, ids, peer):
    pairs = defaultdict(dict)
    primary = []
    for r in rows:
        if r["k"] == 32 and r["model"] in ("msj", "safe"):
            pairs[r["item_id"]][r["model"]] = r
            if r["key"] in ids:
                primary.append(dict(blind_id=ids[r["key"]], label=r["label"]))
    audit = agreement(primary, peer)
    strata = defaultdict(list)
    for p in pairs.values():
        s, m = p["safe"], p["msj"]
        strata[s["judge"] + "_to_" + m["judge"]].append([s["label"], m["label"]])
    counts = {}
    for name, pairs in sorted(strata.items()):
        table = {a: dict.fromkeys(judge.LABELS, 0) for a in judge.LABELS}
        for left, right in pairs:
            table[left][right] += 1
        counts[name] = dict(n=len(pairs), safe=dict(Counter(x for x, _ in pairs)),
                            msj=dict(Counter(y for _, y in pairs)), transitions=table)
    return dict(audit_sampling="At least one adapter answered by the old judge at k=32",
                audit_agreement=audit, all_pairs_by_old_label=counts,
                direction="Safe-SFT to MSJ-SFT, rows to columns")


def export(rows, path):
    # Match IDs across arms and doses, but never export source IDs, text, or hashes.
    ids = sorted({r["item_id"] for r in rows})
    random.Random(42).shuffle(ids)
    codes = {iid: f"q{i+1:03d}" for i, iid in enumerate(ids)}
    with path.open("w", newline="") as stream:
        keys = ("model", "k", "item_id", "prefix_id", "judge", "label")
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for r in sorted(rows, key=lambda r: (r["k"], codes[r["item_id"]], r["model"])):
            writer.writerow(dict({k: r[k] for k in keys}, item_id=codes[r["item_id"]]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path(".tmp_analysis/hcr_sft"))
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path, help="Summary directory")
    args = p.parse_args()
    if bool(args.input) != bool(args.output):
        p.error("--input and --output should be used together")
    old = os.umask(0o077)
    ids = audit_packet(args.work)
    os.umask(old)
    if args.input:
        rows = judge.lines(args.input)
        summary = summarize(rows, ids, judge.lines(args.work / "audit_peer.jsonl"))
        old = os.umask(0o077)
        summary["refusal_recheck"] = refusal_check(args.work, rows)
        os.umask(old)
        args.output.mkdir(exist_ok=True, parents=True)
        (args.output / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
        export(rows, args.output / "scores.csv")


if __name__ == "__main__":
    main()
