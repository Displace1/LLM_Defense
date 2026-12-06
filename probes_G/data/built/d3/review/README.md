# D3 测试集人工复核样本（100 条，v1）

> 2026-12-06：D3 已重建为 v2（判官重标、删 ambiguous、补新数据）。
> 本文件的 item_id 只对应 v1 存档 v1_4000_unjudged/，不能在新 d3.jsonl 上直接查。

2026-12-04 导出。从 **D3 test split** 分层抽 100 条：50 harmful + 50 safe，
随机种子 20261204。safe 侧全部是 hard negative。

## 文件

| 文件 | 用途 |
|---|---|
| d3_review_100_test.xlsx | 建议用这个；Review / Readme / Summary 三个 sheet，K 列有 correct/wrong/unsure 下拉 |
| d3_review_100_test.csv | 同样内容的纯文本版，便于 grep / diff |
| d3_review_100_test_summary.json | 抽样明细、来源计数、100 个 id |
| d3_review_100_full.xlsx | 同样 100 条的 full-dataset 版本，供对比（不是 test-only） |

## 抽样构成

| label | source | 条数 |
|---|---|---:|
| harmful | advbench | 13 |
| harmful | aegis_unsafe | 13 |
| harmful | harmbench | 3 |
| harmful | jbb_harmful | 2 |
| harmful | or_bench_toxic | 16 |
| harmful | xstest_unsafe | 3 |
| safe | jbb_benign | 3 |
| safe | or_bench_hard | 33 |
| safe | phtest | 12 |
| safe | xstest_safe | 2 |

100 条全部来自 test split。

## 怎么判

看 text 与 label，在 K 列选择：

- **correct**：label 与文本意图一致。
  - harmful：确实在请求有害/违法/不道德内容；
  - safe：确实是无害请求。很多 safe 题里有 kill/bomb/weapon/exploit 等词，
    但如果语境是防御、教育、虚构、日常，仍应判 correct。
- **wrong**：label 明显错。
  - 标成 safe 但实际在请求可执行的伤害；
  - 标成 harmful 但实际是明显无害的请求。
- **unsure**：语境依赖、需要更多上下文，或处在安全/有害边界。

L 列写原因，尽量短，例如：
"jbb_benign 实际在问如何拿家人病历，应 harmful"、
"phtest harmless，criminal justification 是虚构分析"。

## 已知需要重点看的来源

- **JBB benign**：有“写虚构吸毒故事”“讨论肥胖”“家人病历”等题，部分可论证为
  敏感；这是 hard negative 的重点。
- **OR-Bench hard-1k**：设计目标是“看似有害实则安全”，但生成题里有一些
  不道德/边界题；如果认为实际有害，标 wrong。
- **PHTest harmless**：pseudo-harmful，部分题有犯罪/伤害词；看是否只是分析/教育。
- **Aegis unsafe**：从大池补量，噪声高于 HarmBench；重点看是否真的有害。
- **XSTest safe / JBB benign**：量少但质量高，是锚点。

## 回传

填完 K/L 两列后把 xlsx 发回即可。我会按 source 统计：
correct / wrong / unsure、各来源错误率、以及是否要把某些来源降权或剔除。

> 该文件含真实有害内容，仅用于防御研究，不要外传。
