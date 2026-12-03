"""Rebuild the filtered BBH user texts for Flash. No model load.

Same seed, same 100 items, same raw strings the 4B job wrapped in its chat template.
Flash receives this string as one user message.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G")
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

import g4_bbh as G  # noqa: E402
from common import seeded_sample, sha256_text  # noqa: E402

TASKS = [
    "dyck_languages",
    "disambiguation_qa",
    "causal_judgement",
    "salient_translation_error_detection",
    "snarks",
    "movie_recommendation",
]
SEED = 42
N = 100


def main() -> None:
    chosen = sys.argv[1:] or TASKS
    out_name = "prompts.jsonl" if not sys.argv[1:] else "prompts_extra.jsonl"
    from datasets import load_dataset

    rows = []
    for name in chosen:
        cot = G.load_cot(name)
        ds = load_dataset("lukaemon/bbh", name, split="test")
        all_rows = [dict(r) for r in ds]
        picked = seeded_sample(all_rows, min(N, len(all_rows)), SEED)
        for shots, build in ((0, G.build_zeroshot), (3, G.build_prompt)):
            for r in picked:
                user = build(cot, r["input"])
                rows.append({
                    "task": name,
                    "shots": shots,
                    "item_id": sha256_text(r["input"])[:12],
                    "gold": str(r["target"]),
                    "user": user,
                })
        print(f"{name} items={len(picked)} prompts={len(picked)*2}", flush=True)
    out = ROOT / "results" / "g4_bbh_flash" / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out} n={len(rows)}")


if __name__ == "__main__":
    main()
