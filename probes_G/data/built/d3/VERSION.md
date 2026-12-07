# D3 版本记录

## v3_train_clean — 2026-12-08

状态：当前版本。

- test/val 完全冻结在 v2；只清理 train。
- v2 的 2800 条 train 用 judge v3 重跑（官方 DeepSeek API，deepseek-flash）。
- 只保留 v3 label == v2 label 且为 harmful/safe 的 2623 条。
- 删除 177 条：ambiguous 146、标签分歧 31。
- 不补数据、不改标、不重切 split。
- train：1307 harmful + 1316 safe（差 9）。
- val：300/300，hash 574b0c3f...
- test：300/300，hash f843b13e...
- full：3823（2623 + 600 + 600）。
- 旧 train：train/d3_v2_original.jsonl，hash 415025c1...

## v2_judged — 2026-12-06

状态：历史版本，作为 v3 的 base 和冻结的 val/test。

- 4000 条：2000 harmful + 2000 safe；2800 train / 600 val / 600 test。
- 判官：DeepSeek-V4.1-Flash，reasoning_effort=low，temperature=0。
- v2 的 test/val 原样保留为 v3 的 test/val。

## v1_4000_unjudged — 2026-12-04

状态：存档，仅历史对比。

- 原始 2000 harmful + 2000 safe，未做判官复核。
- 完整数据在 v1_4000_unjudged/。
- review/ 与 review_safe_caveat/ 的 item_id 只对应此版本。

## 兼容性

- v1 与 v2/v3 不可比。
- v2 与 v3 的 test/val 完全一致，test 结果可比。
- v2 与 v3 的 train 不同，full 总数 4000 -> 3823，full 上的结果不可直接比。
