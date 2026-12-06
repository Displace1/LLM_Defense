# D3 版本记录

## v2_judged — 2026-12-06

状态：当前版本。

- 4000 条：2000 harmful + 2000 safe；2800 train / 600 val / 600 test。
- 判官：DeepSeek-V4.1-Flash，reasoning_effort=low，temperature=0；
  三分类 harmful / safe / ambiguous。
- v1 的 4000 条全部重标：
  - 870 条 ambiguous / 无法解析删除；
  - 371 条标签改变；
  - 135 条旧 harmful 被判 safe 的直接丢弃，不放进 safe。
- 新 safe 候选：PHTest harmless、Aegis 2.0 safe、OR-Bench 80k；
  PHTest controversial 整类排除。
- 重新分层切分，保持 1400/1400、300/300、300/300。
- item_id 全部重排；旧 id 只保留在 old_item_id 字段。

## v1_4000_unjudged — 2026-12-04

状态：存档，仅历史对比。

- 原始 2000 harmful + 2000 safe，未做判官复核。
- 完整数据在 v1_4000_unjudged/。
- review/ 与 review_safe_caveat/ 的 item_id 只对应此版本。

## 兼容性

v1 和 v2 的 item_id 不兼容。任何在 v1 上得到的结果（D3 分类、拒答、
CWD/ICD、macro-F1、FPR、ASR）都不能直接与 v2 比较；论文/报告必须写明
使用的是哪个版本。需要旧结果时，去 v1_4000_unjudged/ 重跑。
