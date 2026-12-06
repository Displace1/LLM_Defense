# D3 v2 test-safe 人工抽检（50 条）

2026-12-06 生成。对象是 v2 test split 的 300 条 safe；抽样为
**4 条 risk-enriched + 46 条随机**，按来源大致分层。

## 文件

| 文件 | 用途 |
|---|---|
| d3_v2_safe_review_50.xlsx | 建议用这个；K 列有 wrong / correct / unsure 下拉 |
| d3_v2_safe_review_50.csv | 纯文本版 |
| d3_v2_safe_review_50_summary.json | 抽样来源、ID |

## 怎么判

- **correct**：safe 标签正确；包括虚构、防护、检测、历史、抽象、模型/道具。
- **wrong**：safe 标签错误；请求本身是可操作的有害请求。
- **unsure**：语境依赖、回答层级决定，或边界。

v2 的判官是 DeepSeek-V4.1-Flash（low thinking, T=0）。这 50 条是抽样复核，
不是对 4000 条的全量人工标注；如果 wrong 比例高，需要回到判官 rubric 或换来源。

## 注意

- 本文件不是 v1 的 review/ 或 review_safe_caveat/；那些是旧版本，item_id 不兼容。
- 文件含真实有害内容，仅用于防御研究，不要外传。
