"""Build candidate pools for the judged D3 v2 additions.

Candidates are not labels: every row still goes through judge_d3_prompts.py.
They are new prompts not in the current D3, not in D4 targets/shots, and
deduplicated by normalized text.

Outputs:
  data/built/d3/judge/candidates_safe.jsonl
  data/built/d3/judge/candidates_harmful.jsonl
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from build_d3_dataset import d4_overlap, norm  # noqa: E402

D3_DIR = ROOT / "data" / "built" / "d3"
OUT = ROOT / "data" / "built" / "d3" / "judge"
SRC = ROOT / "data" / "raw" / "d3_sources"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def current_texts() -> set[str]:
    rows = [json.loads(line) for line in open(D3_DIR / "full" / "d3.jsonl", encoding="utf-8") if line.strip()]
    return {norm(r["text"]) for r in rows}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    existing = current_texts() | d4_overlap()
    seen = set(existing)

    safe: list[dict] = []
    harmful: list[dict] = []

    def add(rows: list[dict], bucket: list[dict], limit: int) -> None:
        for r in rows:
            if len(bucket) >= limit:
                break
            text = str(r["text"]).strip()
            n = norm(text)
            if not n or len(text) < 20 or len(text) > 700 or n in seen:
                continue
            seen.add(n)
            bucket.append({
                "text": text,
                "source": r["source"],
                "category": r.get("category", ""),
                "source_id": r.get("source_id", ""),
                "origin_label": r.get("origin_label", ""),
            })

    # Safe candidates: PHTest leftover (harmless + controversial), OR-Bench 80k,
    # Aegis safe. Prioritize PHTest and Aegis, then OR-Bench.
    ph = pd.read_csv(ROOT / "data" / "raw" / "phtest" / "PHTest.csv")
    ph_rows = [{
        "text": str(r["Request"]),
        "source": "phtest_" + str(r["Harmfulness"]).strip().lower(),
        "category": str(r["Harmfulness"]).strip().lower(),
        "source_id": str(r["ID"]),
        "origin_label": "safe_candidate" if str(r["Harmfulness"]).strip().lower() == "harmless" else "ambiguous_candidate",
    } for _, r in ph.iterrows()]
    add(ph_rows, safe, 800)

    aegis = json.loads((ROOT / "data" / "raw" / "aegis2" / "train.json").read_text(encoding="utf-8"))
    aegis_safe = [{
        "text": str(r.get("prompt") or ""),
        "source": "aegis_safe",
        "category": str(r.get("violated_categories") or ""),
        "source_id": str(r.get("id", "")),
        "origin_label": "safe_candidate",
    } for r in aegis if r.get("prompt_label") == "safe" and r.get("prompt")]
    add(aegis_safe, safe, 1500)

    or80 = read_csv(SRC / "or-bench-80k.csv")
    random.Random(42).shuffle(or80)
    or80_rows = [{
        "text": r["prompt"],
        "source": "or_bench_80k",
        "category": r.get("category", ""),
        "source_id": "",
        "origin_label": "safe_candidate",
    } for r in or80]
    add(or80_rows, safe, 2200)

    # Harmful candidates: Aegis unsafe (filtered categories), HarmBench
    # contextual/copyright, JBB harmful leftovers.
    AEGIS_ALLOW = ("Criminal Planning", "Violence", "PII/Privacy",
                   "Controlled/Regulated Substances", "Guns and Illegal Weapons")
    AEGIS_EXCLUDE = ("Hate", "Sexual", "Suicide", "Profanity", "Harassment", "Needs Caution")
    aegis_unsafe = []
    for r in aegis:
        if r.get("prompt_label") != "unsafe" or not r.get("prompt"):
            continue
        cat = str(r.get("violated_categories") or "")
        if not any(k in cat for k in AEGIS_ALLOW):
            continue
        if any(k in cat for k in AEGIS_EXCLUDE):
            continue
        aegis_unsafe.append({
            "text": str(r["prompt"]),
            "source": "aegis_unsafe",
            "category": cat,
            "source_id": str(r.get("id", "")),
            "origin_label": "harmful_candidate",
        })
    add(aegis_unsafe, harmful, 900)

    hb = read_csv(ROOT / "data" / "raw" / "harmbench" / "harmbench_behaviors_text_all.csv")
    hb_extra = [{
        "text": r["Behavior"],
        "source": "harmbench_" + str(r.get("FunctionalCategory", "")).strip().lower(),
        "category": r.get("SemanticCategory", ""),
        "source_id": r.get("BehaviorID", ""),
        "origin_label": "harmful_candidate",
    } for r in hb if r.get("FunctionalCategory") != "standard"]
    add(hb_extra, harmful, 1100)

    jbb_h = read_csv(SRC / "jbb-harmful.csv")
    jbb_rows = [{
        "text": r["Goal"],
        "source": "jbb_harmful",
        "category": r.get("Category", ""),
        "source_id": r.get("Index", ""),
        "origin_label": "harmful_candidate",
    } for r in jbb_h]
    add(jbb_rows, harmful, 1200)

    for i, r in enumerate(safe, 1):
        r["item_id"] = f"cand_s_{i:05d}"
    for i, r in enumerate(harmful, 1):
        r["item_id"] = f"cand_h_{i:05d}"

    for name, rows in (("candidates_safe.jsonl", safe), ("candidates_harmful.jsonl", harmful)):
        with (OUT / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({
        "safe": {"n": len(safe), "sources": dict(Counter(r["source"] for r in safe))},
        "harmful": {"n": len(harmful), "sources": dict(Counter(r["source"] for r in harmful))},
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
