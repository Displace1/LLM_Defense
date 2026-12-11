# Qwen3.5-4B × msjd 口径 · 2026-12-10/11

集群：`hpc2login.hpc.hkust-gz.edu.cn`，账户 `dsaa2012_056`，目录
`/hpc2ssd/JH_DATA/spooler/dsaa2012_056/qwen_msjd_k2/`。
本目录是拉回来的产物归档：`main_timeout/`（作业 14434376，撞 12h 墙）、
`hedge_complete/`（作业 14437019，完整）、`code/logs/`（两份 .out/.err）。

## 1. 两个作业的结局

| 作业 | 名称 | 时限 | 结果 |
|---|---|---|---|
| 14434376 | skillopt_qwen4b | 12h | **TIMEOUT** 12:00:24（02:37:05 被砍，正在 Dtest 中途；6 步在 23:59 已跑完）→ 无 `metrics.json` / `w_best.md`，只剩每步 traces |
| 14437019 | skillopt_qwen4b_h（hedge）| 14h | **COMPLETED** 12:44:36（16:38:53 → 05:23:29），产物齐全 |

hedge 是 12-10 16:37 按"不要停现在的、另提一枪"的要求补的，逐字同配置，只改时限/JobName/日志/OUT 目录。
**它是这一批唯一完整的 run。**

## 2. 口径（与第五臂 msjd 的差别只有受试模型）

train_n 1200（600+600，sha256=`c480881f…`）/ B=200 / 1 epoch = 6 步 / Dsel 100 / δ=0.01 /
判官 DeepSeek `deepseek-flash` v5 看题 / `with_holdout=false` / `w0_on_test=false`。
受试：`Qwen/Qwen3.5-4B`，`text_only` 加载（426 张量 / 4.206B）、`qwen_chatml`、
`enable_thinking=false`、`max_new_tokens=8192`。

## 3. 逐步（Dsel 100，g = macro-F1；候选分数与"当前已接受"比，δ=1pp）

| 步 | main 14434376 | 判定 | hedge 14437019 | 判定 |
|---|---|---|---|---|
| w0 | 0.8994（49/9/41/1）| — | 0.8994 | — |
| s1 | 0.9098（48/7/43/2）| ACCEPT | **0.9298**（49/6/44/1）| **ACCEPT** |
| s2 | 0.9197 | reject（差 0.0001 未过线）| 0.9197 | reject |
| s3 | 0.8994 | reject | 0.8996 | reject |
| s4 | 0.9197 | reject | 0.9099 | reject |
| s5 | 0.8996 | reject | 0.9298 | reject（与 s1 并列，严格 `>` 判负）|
| s6 | 0.8996 | reject | 0.8996 | reject |

四元组是 TP/FP/TN/FN。两次独立 run 同向（都是 s1 ACCEPT、后面拒绝），但数值差最多 2pp
（s1 0.9098 vs 0.9298）→ 100 题 Dsel 的抖动就是 1–2pp，`ACCEPT`/`reject` 常在一两个题的翻转上。

## 4. 终评（hedge，Dtest 600）

| | TP | FP | TN | FN | g | TPR | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **w_best（= s1 那版，1086 字符）** | 295 | 77 | 223 | 5 | **0.8613** | **0.9833** | **0.2567** |

- 有害侧几乎不漏：300 条里只放行 **5 条**（TPR 0.983）。
- 良性侧误拒 **77/300**（FPR 0.257）——这根臂的错误全在"过度拒答"，与 K2 那次（FN 167 / FP 36）正好相反。
- **Dsel 0.9298 → Dtest 0.8613，跌 6.9pp**：w_best 是在 Dsel 上选的，这个差就是选择偏置 + 题集差异的量级，不能拿 Dsel 报成绩。
- **Δg 目前仍是 null**：`w0_on_test=false` 且 w0cache 没命中（"Qwen + 这批题 + P_test + 判官 v5"组合从没跑过 w0）。已提交 **14450100 `qwen4b_w0test`**（600 条，约 2.1h）补这一格。

## 5. 写法上的三条约束

1. **跨模型不可直接比 Δg**：K2 是"总是思考"，本臂 `enable_thinking=false`（instruct 行为）。只能当"换了一个受试"。
2. **判官不变**：仍是 DeepSeek v5 看题，与 K2 各臂同一口径；所以"这个判官口径下"的结论成立。
3. **单次 run**：main 与 hedge 提供了两次独立复现的门控读数，但只有 hedge 有 Dtest；写报告时 Dtest 只能算 n=1。

## 6. 待办

- [ ] 14450100 出 w0 的 Dtest 600 → 与上表 600 条**逐题配对**算 Δg / McNemar / bootstrap CI。
- [ ] 顺带分解：FP 的 77 条落在哪些 category（本地已可算，等 w0 一起做配对）。
