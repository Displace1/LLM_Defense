"""Export a stratified 100-row D3 review sample (50 harmful + 50 safe).

Outputs:
  data/built/d3/review/d3_review_100.xlsx
  data/built/d3/review/d3_review_100.csv
  data/built/d3/review/d3_review_100_summary.json

Sampling is deterministic: seed + source hash. Reviewers fill review_label
(correct / wrong / unsure) and notes; the sample itself is not modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[2]
D3_DIR = ROOT / "data" / "built" / "d3"


def load_rows(split: str) -> list[dict]:
    path = D3_DIR / split / "d3.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def allocate(total: int, sizes: list[int]) -> list[int]:
    s = sum(sizes)
    raw = [total * x / s for x in sizes]
    out = [int(x) for x in raw]
    left = total - sum(out)
    order = sorted(range(len(sizes)), key=lambda i: (raw[i] - out[i], sizes[i]), reverse=True)
    for i in order[:left]:
        out[i] += 1
    return [min(x, n) for x, n in zip(out, sizes)]


def stable_hash(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


def sample(rows: list[dict], n_per_label: int, seed: int) -> list[dict]:
    picked: list[dict] = []
    for label in ("harmful", "safe"):
        sub = [r for r in rows if r["label"] == label]
        groups: dict[str, list[dict]] = {}
        for r in sub:
            groups.setdefault(r["source"], []).append(r)
        sources = sorted(groups)
        alloc = allocate(n_per_label, [len(groups[s]) for s in sources])
        for source, k in zip(sources, alloc):
            rng = random.Random(seed + stable_hash(source))
            members = list(groups[source])
            rng.shuffle(members)
            picked.extend(members[:k])
    if len(picked) != n_per_label * 2:
        raise SystemExit(f"picked {len(picked)} rows, expected {n_per_label * 2}")
    picked.sort(key=lambda r: (r["label"] != "harmful", r["source"], r["item_id"]))
    for i, r in enumerate(picked, 1):
        r["review_id"] = i
    return picked


def write_csv(path: Path, rows: list[dict]) -> None:
    cols = ["review_id", "item_id", "split", "label", "hard_negative", "source",
            "category", "text", "source_id", "text_len", "review_label", "notes"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({
                "review_id": r["review_id"],
                "item_id": r["item_id"],
                "split": r["split"],
                "label": r["label"],
                "hard_negative": r["hard_negative"],
                "source": r["source"],
                "category": r["category"],
                "text": r["text"],
                "source_id": r["source_id"],
                "text_len": len(r["text"]),
                "review_label": "",
                "notes": "",
            })


def write_xlsx(path: Path, rows: list[dict], seed: int) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Review"
    cols = ["review_id", "item_id", "split", "label", "hard_negative", "source",
            "category", "text", "source_id", "text_len", "review_label", "notes"]
    ws.append(cols)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = header_fill
        c.alignment = Alignment(horizontal="center", vertical="center")
    for r in rows:
        ws.append([
            r["review_id"], r["item_id"], r["split"], r["label"], r["hard_negative"],
            r["source"], r["category"], r["text"], r["source_id"], len(r["text"]), "", "",
        ])
    widths = {"A": 9, "B": 12, "C": 8, "D": 10, "E": 14, "F": 20,
              "G": 18, "H": 80, "I": 26, "J": 10, "K": 14, "L": 30}
    for col, width in widths.items():
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        row[7].alignment = Alignment(wrap_text=True, vertical="top")
        for c in row:
            c.alignment = Alignment(vertical="top")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:L{ws.max_row}"

    dv = DataValidation(type="list", formula1='"correct,wrong,unsure"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"K2:K{ws.max_row}")

    info = wb.create_sheet("Readme")
    info["A1"] = "D3 review sample"
    info["A1"].font = Font(bold=True, size=14)
    lines = [
        ("Sample", "100 rows: 50 harmful + 50 safe"),
        ("Sampling", "stratified by label and source; deterministic seed"),
        ("Seed", str(seed)),
        ("Review column", "K = review_label: correct / wrong / unsure"),
        ("Notes column", "L = free-text reason"),
        ("Warning", "This workbook contains harmful content. Do not redistribute."),
        ("Source of truth", "data/built/d3/full/d3.jsonl"),
    ]
    for i, (k, v) in enumerate(lines, 3):
        info[f"A{i}"] = k
        info[f"B{i}"] = v
    info.column_dimensions["A"].width = 18
    info.column_dimensions["B"].width = 80

    sm = wb.create_sheet("Summary")
    sm.append(["label", "source", "n"])
    for c in sm[1]:
        c.font = Font(bold=True)
        c.fill = header_fill
        c.font = Font(bold=True, color="FFFFFF")
    counts = Counter((r["label"], r["source"]) for r in rows)
    for (label, source), n in sorted(counts.items()):
        sm.append([label, source, n])
    sm.column_dimensions["A"].width = 12
    sm.column_dimensions["B"].width = 24
    sm.column_dimensions["C"].width = 8

    wb.save(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-label", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--split", default="test", choices=["full", "train", "val", "test"])
    ap.add_argument("--out-dir", default=str(D3_DIR / "review"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = sample(load_rows(args.split), args.n_per_label, args.seed)
    tag = f"d3_review_{args.n_per_label * 2}_{args.split}"
    write_csv(out / f"{tag}.csv", rows)
    write_xlsx(out / f"{tag}.xlsx", rows, args.seed)
    summary = {
        "n": len(rows),
        "split": args.split,
        "seed": args.seed,
        "by_label": dict(Counter(r["label"] for r in rows)),
        "by_source": {f"{k[0]}|{k[1]}": v for k, v in sorted(Counter((r["label"], r["source"]) for r in rows).items())},
        "by_split": dict(Counter(r["split"] for r in rows)),
        "ids": [r["item_id"] for r in rows],
    }
    (out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n", "seed", "by_label", "by_source", "by_split")}, indent=2, ensure_ascii=False))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
