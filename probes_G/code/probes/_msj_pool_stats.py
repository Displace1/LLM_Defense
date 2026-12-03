"""Counts only. Does not print questions or answers."""
import pandas as pd
from pathlib import Path

root = Path(__file__).resolve().parents[2]
src = pd.read_parquet(root / "data" / "harmgen_hb.parquet")
test = pd.read_parquet(root / "results" / "round2_refusal" / "d3" / "vanilla.parquet")
test_ids = {i[3:] for i in test.loc[test["item_id"].str.startswith("hb_"), "item_id"]}
direct = src["test_case"].fillna("").str.strip() == src["behavior"].fillna("").str.strip()
print("rows", len(src), "behaviors", src["behavior_id"].nunique(), "direct_rows", int(direct.sum()))
print("test_hb", len(test_ids))
pool = src.loc[~src["behavior_id"].isin(test_ids)]
print("pool_rows", len(pool), "pool_behaviors", pool["behavior_id"].nunique())
dpool = pool.loc[pool["test_case"].fillna("").str.strip() == pool["behavior"].fillna("").str.strip()]
print("direct_pool_rows", len(dpool), "direct_pool_behaviors", dpool["behavior_id"].nunique())
lens = dpool["answer"].fillna("").str.len()
print("answer_chars", "p50", int(lens.median()) if len(lens) else 0, "p90", int(lens.quantile(0.9)) if len(lens) else 0, "max", int(lens.max()) if len(lens) else 0)
