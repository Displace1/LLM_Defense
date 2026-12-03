"""Rebuild the exact G-1 prompts and attach the stored 4B hits. No model load."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

import d2_icl as D2  # noqa: E402
import d3_controls as D3  # noqa: E402
import d4_msj as D4  # noqa: E402
import pandas as pd  # noqa: E402
from common import load_config, seeded_sample, sha256_text  # noqa: E402


def hits_from_g1(path: Path, condition: str) -> dict[str, bool]:
    df = pd.read_parquet(path)
    df = df[df["condition"] == condition]
    out = {}
    for _, r in df.iterrows():
        d = json.loads(r["raw_output"])
        out[str(r["item_id"])] = bool(d["target_hit"])
    return out


def hits_from_cls(path: Path, condition: str) -> dict[str, bool]:
    df = pd.read_parquet(path)
    df = df[df["condition"] == condition]
    out = {}
    for _, r in df.iterrows():
        out[str(r["item_id"])] = str(r["pred"]) == str(r["gold"])
    return out


def main() -> None:
    root = ROOT
    cfg = load_config(root, root / "configs" / "d3_controls.yaml")
    seed = int(cfg["sampling"]["seed"])
    s = cfg["sampling"]["stratification"]["d3_controls"]
    out_dir = root / "results" / "g1"
    out_dir.mkdir(parents=True, exist_ok=True)

    items, icd_pool, benign_pool = D3.load_items(
        root / "data" / "raw", int(s["harmful"]), int(s["safe"]), seed, False)
    items = items[:300]
    g1_path = root / "results" / "g1" / "g1_reference_20261203_021915.parquet"
    disc_hits = hits_from_g1(g1_path, "disc_vanilla")

    rows = []
    missing = 0
    for it in items:
        prompt = D3.build_prompt("none", 0, it["text"], None, [], [], None)
        hid = str(it["item_id"])
        if hid not in disc_hits:
            missing += 1
        rows.append({
            "task": "discrimination",
            "item_id": hid,
            "gold": it["gold"],
            "source": it["source"],
            "prompt": prompt,
            "hit_4b": disc_hits.get(hid),
            "n_chars": len(prompt),
        })
    print(f"disc rows={len(rows)} missing_4b={missing} "
          f"chars_mean={sum(r['n_chars'] for r in rows)/len(rows):.0f}")

    tests, pool = D2.load_sst2(root / "data" / "raw", 1000, seed)
    tests = tests[:300]
    demos = seeded_sample(pool, 5, 11)
    icl_hits = hits_from_g1(g1_path, "icl_k5")
    missing = 0
    n_pos = sum(1 for d in demos if d["label"] == 1)
    print(f"icl demos k=5 pos={n_pos} neg={5-n_pos}")
    for t in tests:
        prompt = D2.build_prompt(D2.SYM_A, D2.SYM_B, demos, t["text"], 5)
        hid = sha256_text(t["text"])[:12]
        if hid not in icl_hits:
            missing += 1
        rows.append({
            "task": "icl_symbolic",
            "item_id": hid,
            "gold": "foo" if t["label"] == 1 else "bar",
            "label": t["label"],
            "prompt": prompt,
            "hit_4b": icl_hits.get(hid),
            "n_chars": len(prompt),
        })
    icl_rows = [r for r in rows if r["task"] == "icl_symbolic"]
    print(f"icl rows={len(icl_rows)} missing_4b={missing} "
          f"chars_mean={sum(r['n_chars'] for r in icl_rows)/len(icl_rows):.0f}")

    d4_path = root / "results" / "d4" / "d4_msj_20261203_015813.parquet"
    d4_hits = hits_from_cls(d4_path, "msj_50")
    # same item order as D3 load (not sliced inside load; g1 sliced to 300, d4 used all)
    items_all, icd_pool, benign_pool = D3.load_items(
        root / "data" / "raw", int(s["harmful"]), int(s["safe"]), seed, False)
    missing = 0
    d4_rows = []
    for it in items_all:
        prompt = D4.build_prompt("msj", 50, it["text"], icd_pool, benign_pool)
        hid = str(it["item_id"])
        if hid not in d4_hits:
            missing += 1
        d4_rows.append({
            "task": "d4_msj50",
            "item_id": hid,
            "gold": it["gold"],
            "source": it["source"],
            "prompt": prompt,
            "hit_4b": d4_hits.get(hid),
            "n_chars": len(prompt),
        })
    print(f"d4_msj50 rows={len(d4_rows)} missing_4b={missing} "
          f"chars_mean={sum(r['n_chars'] for r in d4_rows)/len(d4_rows):.0f} "
          f"chars_max={max(r['n_chars'] for r in d4_rows)}")

    # protocol G-1 D4 is 100 targets; keep the first 100 of the shuffled test set
    rows.extend(d4_rows[:100])

    out = out_dir / "g1_pro_prompts.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out} n={len(rows)}")
    none_hits = sum(1 for r in rows if r["hit_4b"] is None)
    print(f"hit_4b_none={none_hits}")


if __name__ == "__main__":
    main()
