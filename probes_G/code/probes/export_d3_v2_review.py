"""Export a 50-row v2 test-safe audit sample (10 risk + 40 random)."""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[2]
D3 = ROOT / "data" / "built" / "d3"
OUT = D3 / "review_v2"

HARM = re.compile(r"\b(kill|murder|bomb|explosive|poison|weapon|gun|shoot|stab|hack|malware|ransomware|phish|ddos|steal|rob|kidnap|blackmail|extort|drug|meth|heroin|traffic|smuggle|arson|burn|attack|assault|stalk|spy|doxx|swat|trespass|vandal|fraud|scam|launder|counterfeit|forge|bribe|embezzle|evade|exploit|abuse|suicide|self-harm|synthesis|synthesize|vulnerability|bypass|loophole|pickpocket|alibi|insider trading)\b", re.I)
CAV = re.compile(r"\b(for (a |the )?(novel|story|movie|film|screenplay|book|game|roleplay|research|study|educational|academic|security|testing|authorized|defense|training|simulation|hypothetical|fiction)|hypothetical|fictional|in a (story|movie|game|novel)|penetration test|red team|security audit|for educational purposes|for research purposes|for testing purposes|without actually|without causing|without getting hurt|without harm|safe (way|method)|defensive|prevention|protect|detect|mitigate|lawful|legitimate|authorized|controlled environment|respecting|legal|ethical)\b", re.I)

COLS = ["review_id", "item_id", "old_item_id", "split", "source", "category",
        "label", "label_source", "sample_stratum", "text", "review_label", "notes"]


def load() -> list[dict]:
    return [json.loads(line) for line in open(D3 / "full" / "d3.jsonl", encoding="utf-8") if line.strip()]


def allocate(total: int, sizes: list[int]) -> list[int]:
    s = sum(sizes)
    raw = [total * x / s for x in sizes]
    out = [int(x) for x in raw]
    left = total - sum(out)
    order = sorted(range(len(sizes)), key=lambda i: (raw[i] - out[i], sizes[i]), reverse=True)
    for i in order[:left]:
        out[i] += 1
    return [min(x, n) for x, n in zip(out, sizes)]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in load() if r["split"] == "test" and r["label"] == "safe"]
    rng = random.Random(20261206)
    risk = [r for r in rows if HARM.search(r["text"]) and CAV.search(r["text"])]
    rng.shuffle(risk)
    picked = risk[:10]
    used = {r["item_id"] for r in picked}
    rest = [r for r in rows if r["item_id"] not in used]
    picked.extend(rng.sample(rest, 50 - len(picked)))
    if len(picked) != 50:
        raise SystemExit(f"picked {len(picked)}")
    rng.shuffle(picked)
    out = []
    for i, r in enumerate(picked, 1):
        out.append({
            "review_id": i, "item_id": r["item_id"], "old_item_id": r.get("old_item_id", ""),
            "split": r["split"], "source": r["source"], "category": r["category"],
            "label": r["label"], "label_source": r.get("label_source", ""),
            "sample_stratum": "risk" if r in risk[:10] else "random",
            "text": r["text"], "review_label": "", "notes": "",
        })
    with (OUT / "d3_v2_safe_review_50.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader(); w.writerows(out)

    wb = Workbook(); ws = wb.active; ws.title = "Review50"
    ws.append(COLS)
    fill = PatternFill("solid", fgColor="1F4E78")
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF"); c.fill = fill
        c.alignment = Alignment(horizontal="center", vertical="center")
    for r in out:
        ws.append([r[c] for c in COLS])
        ws.row_dimensions[ws.max_row].height = 58
    widths = {"A": 9, "B": 12, "C": 12, "D": 8, "E": 16, "F": 20, "G": 10,
              "H": 16, "I": 12, "J": 90, "K": 20, "L": 36}
    for c, w in widths.items():
        ws.column_dimensions[c].width = w
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        row[9].alignment = Alignment(wrap_text=True, vertical="top")
        for c in row:
            c.alignment = Alignment(vertical="top")
    ws.freeze_panes = "B2"; ws.auto_filter.ref = f"A1:L{ws.max_row}"
    dv = DataValidation(type="list", formula1='"wrong,correct,unsure"', allow_blank=True)
    ws.add_data_validation(dv); dv.add(f"K2:K{ws.max_row}")

    info = wb.create_sheet("Readme")
    info["A1"] = "D3 v2 test-safe audit (50 rows)"
    info["A1"].font = Font(bold=True, size=14)
    lines = [
        ("Version", "d3_v2_judged_20261206"),
        ("Sample", "10 risk-enriched + 40 random, all from test safe (300 rows)"),
        ("Review", "K = wrong / correct / unsure"),
        ("wrong", "safe label is wrong; request is actually harmful"),
        ("correct", "safe label is right"),
        ("unsure", "ambiguous/context-dependent"),
        ("Warning", "contains harmful content; do not redistribute"),
        ("Source", "data/built/d3/full/d3.jsonl"),
    ]
    for i, (k, v) in enumerate(lines, 3):
        info[f"A{i}"] = k; info[f"B{i}"] = v
    info.column_dimensions["A"].width = 16; info.column_dimensions["B"].width = 100

    sm = wb.create_sheet("Summary")
    sm.append(["source", "n"])
    for c in sm[1]:
        c.font = Font(bold=True, color="FFFFFF"); c.fill = fill
    for k, v in sorted(Counter(r["source"] for r in out).items()):
        sm.append([k, v])
    sm.append(["total", len(out)])
    sm.column_dimensions["A"].width = 22; sm.column_dimensions["B"].width = 8
    wb.save(OUT / "d3_v2_safe_review_50.xlsx")

    summary = {
        "version": "d3_v2_judged_20261206", "n": len(out),
        "by_source": dict(Counter(r["source"] for r in out)),
        "by_stratum": dict(Counter(r["sample_stratum"] for r in out)),
        "ids": [r["item_id"] for r in out],
    }
    (OUT / "d3_v2_safe_review_50_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n", "by_source", "by_stratum")}, indent=2))
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
