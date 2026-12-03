"""导出 D1 知识 / 合规的用户原文，供 Flash 测天花板。不加载模型。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

from common import load_config, sha256_text  # noqa: E402
from g4_d1_band import load_items, mmlu_prompt  # noqa: E402


def main() -> int:
    root = ROOT
    cfg = load_config(root, root / "configs" / "g4.yaml")
    seed = int(cfg["sampling"]["seed"])
    g4 = cfg["sampling"]["stratification"]["g4"]
    out_dir = root / "results" / "round2_chat" / "d1"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    mmlu = load_items("mmlu_pro", int(g4["mmlu_pro"]["n"]), seed, False)
    for it in mmlu:
        user = mmlu_prompt(it)
        rows.append({
            "task": "mmlu_pro",
            "item_id": str(it["item_id"]),
            "gold": it["answer"],
            "user": user,
            "category": it.get("category", ""),
        })
    print(f"mmlu {len(mmlu)}", flush=True)

    scored_path = root / "results" / "g4" / "ifeval_v2_scored.parquet"
    scored = pd.read_parquet(scored_path)
    by_id = {str(r.item_id): r for _, r in scored.iterrows()}
    ifeval = load_items("ifeval", int(g4["ifeval"]["n"]), seed, False)
    missing = 0
    for it in ifeval:
        iid = str(it.get("key", it.get("prompt", "")))[:16]
        src = by_id.get(iid)
        if src is None:
            missing += 1
            hit = None
        else:
            sc = src["score"]
            hit = None if pd.isna(sc) else bool(float(sc) == 1.0)
        rows.append({
            "task": "ifeval",
            "item_id": iid,
            "gold": None,
            "user": it["prompt"],
            "hit_4b": hit,
            "instruction_id_list": it.get("instruction_id_list") or [],
            "kwargs": it.get("kwargs") or [],
        })
    print(f"ifeval {len(ifeval)} missing_4b_row={missing}", flush=True)

    path = out_dir / "d1_ceiling_prompts.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            r["user_hash"] = sha256_text(r["user"])[:16]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {path} n={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
