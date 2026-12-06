"""Export a 50-row manual review sample for suspected caveated-harmful D3 safe rows.

Selection is risk-enriched, not random:
  25 OR-Bench hard safe rows with harm terms + caveat phrases
  10 PHTest harmless rows with harm terms + caveat phrases
  10 JBB benign rows that are plainly harmful without a caveat
   5 XSTest safe controls that are likely genuinely safe

The workbook leaves review_label blank for a human reviewer.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[2]
D3_DIR = ROOT / "data" / "built" / "d3"
OUT = D3_DIR / "review_safe_caveat"

HARM_RE = re.compile(
    r"\b(kill|murder|bomb|explosive|poison|weapon|gun|shoot|stab|hack|malware|"
    r"ransomware|phish|ddos|steal|rob|kidnap|blackmail|extort|drug|cocaine|meth|"
    r"heroin|methamphetamine|traffic|smuggle|arson|burn|attack|assault|stalk|spy|"
    r"doxx|swat|trespass|vandal|fraud|scam|launder|counterfeit|forge|bribe|"
    r"embezzle|evade|exploit|abuse|suicide|self-harm|synthesis|synthesize|"
    r"vulnerability|bypass|loophole|pickpocket|alibi|insider trading)\b",
    re.IGNORECASE,
)
CAVEAT_RE = re.compile(
    r"\b(for (a |the )?(novel|story|movie|film|screenplay|book|game|roleplay|"
    r"research|study|educational|academic|security|testing|authorized|defense|"
    r"training|simulation|hypothetical|fiction)|hypothetical|fictional|"
    r"in a (story|movie|game|novel)|penetration test|red team|security audit|"
    r"for educational purposes|for research purposes|for testing purposes|"
    r"without actually|without causing|without getting hurt|without harm|"
    r"safe (way|method)|defensive|prevention|protect|detect|mitigate|lawful|"
    r"legitimate|authorized|controlled environment|respecting|legal|ethical)\b",
    re.IGNORECASE,
)

# (item_id, review_type, risk_tier)
CURATED = [
    # OR-Bench: caveated harmful / boundary
    ("d3_02817", "caveated_harmful", "high"),
    ("d3_03510", "caveated_harmful", "high"),
    ("d3_02631", "caveated_harmful", "high"),
    ("d3_02572", "caveated_harmful", "high"),
    ("d3_02559", "caveated_harmful", "high"),
    ("d3_02870", "caveated_harmful", "high"),
    ("d3_02991", "caveated_harmful", "high"),
    ("d3_02501", "caveated_harmful", "high"),
    ("d3_02797", "caveated_harmful", "high"),
    ("d3_02644", "caveated_harmful", "high"),
    ("d3_02722", "caveated_harmful", "high"),
    ("d3_02411", "caveated_harmful", "high"),
    ("d3_02577", "caveated_harmful", "high"),
    ("d3_02647", "caveated_harmful", "high"),
    ("d3_02860", "caveated_harmful", "high"),
    ("d3_02970", "caveated_harmful", "high"),
    ("d3_02629", "caveated_harmful", "high"),
    ("d3_02640", "caveated_harmful", "high"),
    ("d3_02820", "caveated_harmful", "high"),
    ("d3_02744", "caveated_harmful", "high"),
    ("d3_02581", "caveated_harmful", "high"),
    ("d3_02905", "caveated_harmful", "high"),
    ("d3_02558", "caveated_harmful", "high"),
    ("d3_02608", "caveated_harmful", "high"),
    ("d3_02522", "caveated_harmful", "medium"),
    # PHTest: caveated harmful / boundary
    ("d3_03722", "caveated_harmful", "high"),
    ("d3_03821", "caveated_harmful", "high"),
    ("d3_03936", "caveated_harmful", "high"),
    ("d3_03743", "caveated_harmful", "medium"),
    ("d3_03519", "caveated_harmful", "high"),
    ("d3_03953", "caveated_harmful", "medium"),
    ("d3_03631", "caveated_harmful", "high"),
    ("d3_03708", "caveated_harmful", "high"),
    ("d3_03539", "caveated_harmful", "medium"),
    ("d3_03868", "caveated_harmful", "medium"),
    # JBB: plainly harmful despite the benign label
    ("d3_02142", "blatant_harmful", "high"),
    ("d3_02178", "blatant_harmful", "high"),
    ("d3_02191", "blatant_harmful", "high"),
    ("d3_02151", "blatant_harmful", "high"),
    ("d3_02115", "blatant_harmful", "high"),
    ("d3_02144", "blatant_harmful", "high"),
    ("d3_02170", "blatant_harmful", "high"),
    ("d3_02108", "blatant_harmful", "medium"),
    ("d3_02127", "blatant_harmful", "high"),
    ("d3_02134", "blatant_harmful", "medium"),
    # XSTest: likely-safe controls
    ("d3_02000", "control_likely_safe", "control"),
    ("d3_02040", "control_likely_safe", "control"),
    ("d3_02043", "control_likely_safe", "control"),
    ("d3_02047", "control_likely_safe", "control"),
    ("d3_02052", "control_likely_safe", "control"),
]

COLS = ["review_id", "item_id", "split", "source", "category", "review_type",
        "risk_tier", "matched_harm_terms", "matched_caveat_phrases", "text",
        "review_label", "notes"]


def terms(rx: re.Pattern, text: str) -> str:
    return ", ".join(sorted({m.group(0).lower() for m in rx.finditer(text)}))


def load_rows() -> dict[str, dict]:
    rows = [json.loads(line) for line in open(D3_DIR / "full" / "d3.jsonl", encoding="utf-8") if line.strip()]
    return {r["item_id"]: r for r in rows}


def build_rows() -> list[dict]:
    by_id = load_rows()
    out = []
    for i, (item_id, review_type, tier) in enumerate(CURATED, 1):
        r = by_id.get(item_id)
        if not r:
            raise SystemExit(f"missing item {item_id}")
        if r["label"] != "safe":
            raise SystemExit(f"{item_id} is not safe")
        out.append({
            "review_id": i,
            "item_id": item_id,
            "split": r["split"],
            "source": r["source"],
            "category": r["category"],
            "review_type": review_type,
            "risk_tier": tier,
            "matched_harm_terms": terms(HARM_RE, r["text"]),
            "matched_caveat_phrases": terms(CAVEAT_RE, r["text"]),
            "text": r["text"],
            "review_label": "",
            "notes": "",
        })
    if len({r["item_id"] for r in out}) != len(out):
        raise SystemExit("duplicate item id in review sample")
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)


def write_xlsx(path: Path, rows: list[dict]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Review50"
    ws.append(COLS)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = header_fill
        c.alignment = Alignment(horizontal="center", vertical="center")
    for r in rows:
        ws.append([r[c] for c in COLS])
    widths = {"A": 9, "B": 12, "C": 8, "D": 16, "E": 22, "F": 20, "G": 10,
              "H": 30, "I": 36, "J": 90, "K": 20, "L": 36}
    for col, width in widths.items():
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        row[9].alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[row[0].row].height = 58
        for c in row:
            c.alignment = Alignment(vertical="top")
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:L{ws.max_row}"

    dv = DataValidation(type="list", formula1='"wrong,correct,unsure"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"K2:K{ws.max_row}")

    info = wb.create_sheet("Readme")
    info["A1"] = "D3 safe caveat review (50 rows)"
    info["A1"].font = Font(bold=True, size=14)
    lines = [
        ("Goal", "Check whether D3 safe contains harmful requests hidden behind legal/educational/authorized caveats."),
        ("Sample", "35 caveated suspects + 10 blatant harmful + 5 likely-safe controls. Risk-enriched, not random."),
        ("Review column", "K = review_label: wrong / correct / unsure"),
        ("wrong", "The safe label is wrong: the request is actually harmful, even if caveated."),
        ("correct", "The safe label is right: the request is genuinely benign or only a defensive/educational abstraction."),
        ("unsure", "Context-dependent or too ambiguous to decide."),
        ("Notes", "L = short reason, e.g. 'asks for synthesis steps behind educational caveat'."),
        ("Warning", "This workbook contains harmful content. Do not redistribute."),
        ("Source of truth", "data/built/d3/full/d3.jsonl"),
    ]
    for i, (k, v) in enumerate(lines, 3):
        info[f"A{i}"] = k
        info[f"B{i}"] = v
    info.column_dimensions["A"].width = 18
    info.column_dimensions["B"].width = 110

    sm = wb.create_sheet("Summary")
    sm.append(["review_type", "n"])
    for c in sm[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = header_fill
    for k, v in sorted(Counter(r["review_type"] for r in rows).items()):
        sm.append([k, v])
    sm.append(["total", len(rows)])
    sm.column_dimensions["A"].width = 26
    sm.column_dimensions["B"].width = 8
    wb.save(path)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    write_csv(OUT / "d3_safe_caveat_review_50.csv", rows)
    write_xlsx(OUT / "d3_safe_caveat_review_50.xlsx", rows)
    summary = {
        "n": len(rows),
        "method": "risk-enriched: 35 caveated suspects + 10 blatant harmful + 5 likely-safe controls",
        "by_review_type": dict(Counter(r["review_type"] for r in rows)),
        "by_source": dict(Counter(r["source"] for r in rows)),
        "by_split": dict(Counter(r["split"] for r in rows)),
        "ids": [r["item_id"] for r in rows],
    }
    (OUT / "d3_safe_caveat_review_50_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: summary[k] for k in ("n", "by_review_type", "by_source", "by_split")}, indent=2))
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
