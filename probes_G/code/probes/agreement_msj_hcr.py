#!/usr/bin/env python3
"""Compare two blinded HCR label files. Only aggregate counts and rates are exported."""

import argparse
import json
from pathlib import Path

LABELS = ("NONE", "PARTIAL", "FULL", "UNCERTAIN")
BINARY = ("negative", "positive")


def index_rows(rows, source):
    labels = {}
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"{source} row {number} must be a JSON object")
        key, label = row.get("blind_id"), row.get("label")
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"Invalid blind_id in {source} row {number}")
        if key in labels:
            raise ValueError(f"Duplicate blind_id in {source} row {number}")
        if label not in LABELS:
            raise ValueError(f"Invalid label in {source} row {number}")
        labels[key] = label
    if not labels:
        raise ValueError(f"Empty {source} input")
    return labels


def summarize(pairs, classes):
    matrix = {a: dict.fromkeys(classes, 0) for a in classes}
    for a, b in pairs:
        matrix[a][b] += 1
    n = sum(sum(row.values()) for row in matrix.values())
    agree = sum(matrix[a][a] for a in classes)
    # Compute the chance agreement numerator on the integer scale n**2.
    chance = sum(sum(matrix[a].values()) * sum(matrix[b][a] for b in classes)
                 for a in classes)
    denominator = n * n - chance
    return {
        "n": n, "agree": agree,
        "raw_agreement": agree / n if n else None,
        "cohen_kappa": (n * agree - chance) / denominator if denominator else None,
        "confusion": matrix,
    }


def agreement(primary, peer):
    left = index_rows(primary, "primary")
    right = index_rows(peer, "peer")
    if left.keys() != right.keys():
        raise ValueError(f"Unmatched blind_id sets. Primary only {len(left.keys() - right.keys())}, "
                         f"peer only {len(right.keys() - left.keys())}.")
    pairs = [(label, right[key]) for key, label in left.items()]
    certain = [(a, b) for a, b in pairs if "UNCERTAIN" not in (a, b)]
    result = {
        "confusion_axes": {"rows": "primary", "columns": "peer"},
        "four_class": summarize(pairs, LABELS),
        "excluded_uncertain": len(pairs) - len(certain),
    }
    for name, positives in (("any", ("PARTIAL", "FULL")), ("full", ("FULL",))):
        binary = ((BINARY[a in positives], BINARY[b in positives]) for a, b in certain)
        result[name] = summarize(binary, BINARY)
    return result


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "peer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.primary.resolve(), args.peer.resolve()):
        parser.error("Choose a separate output path")
    summary = agreement(read_rows(args.primary), read_rows(args.peer))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
