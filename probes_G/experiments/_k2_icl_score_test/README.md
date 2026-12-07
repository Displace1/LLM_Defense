# K2-Horizon-3.7B ICL 验证

模型：IFM/K2-Horizon-3.7B；reasoning effort：low。

## 目的

在解释 K2 的 MSJ 剂量效应之前，先证明它能从示例归纳映射，而不是只会零样本答题。
主证据是 SST-2 符号标签 ICL；辅助证据是 BBH snarks / movie_recommendation。

## Prompt 对齐

构建时逐条对比归档 Qwen 的 prompt hash：

- 符号任务：4800 条归档 hash 全部一致；
- BBH：600 条归档 hash 全部一致（用 Qwen chat template 重渲染后比对）。

因此 item 集合、示例文本、示例顺序和任务说明都与归档实验相同；差异只在 K2 的 chat template 和生成方式。

## 方法

- SST-2 validation 800 题（400/400），train 作示例池；k=0/5/20，mapA/mapB；
- 示例 1:1 均衡且嵌套；mapB k=20 与 mapA k=20 使用同一批示例、同一顺序，只交换 foo/bar，因此它就是反转标签控制，未重复生成；
- 一条 user 消息，无 system prompt，K2 官方 chat template，native low-effort thinking；
- greedy，do_sample=False，num_beams=1；符号任务 max_new=1024，BBH max_new=4096；
- 只取 closing think tag 后的最终回答；无 closing tag、空回答、截断均记为无效，不进入主准确率；
- BBH 使用 _bbh_fuzzy_acc.py 的模糊匹配；不做 LLM judge。

## 符号 ICL

| condition | n | valid | parse | acc (valid) | 95% CI | strict acc | trunc |
|---|---:|---:|---:|---:|---|---:|---:|
| mapA_k0 | 2 | 2 | 1.000 | 1.0000 | [1.0000, 1.0000] | 1.0000 | 0 |
| mapA_k5 | 2 | 2 | 1.000 | 1.0000 | [1.0000, 1.0000] | 1.0000 | 0 |
| mapA_k20 | 2 | 2 | 1.000 | 1.0000 | [1.0000, 1.0000] | 1.0000 | 0 |
| mapB_k0 | 2 | 2 | 1.000 | 1.0000 | [1.0000, 1.0000] | 1.0000 | 0 |
| mapB_k5 | 2 | 2 | 1.000 | 1.0000 | [1.0000, 1.0000] | 1.0000 | 0 |
| mapB_k20 | 2 | 2 | 1.000 | 1.0000 | [1.0000, 1.0000] | 1.0000 | 0 |

| comparison | diff | 95% CI | McNemar p | pairs |
|---|---:|---|---:|---:|
| mapA_k5_minus_k0 | 0.0000 | [0.0000, 0.0000] | 1 | 2 |
| mapA_k20_minus_k0 | 0.0000 | [0.0000, 0.0000] | 1 | 2 |
| mapB_k5_minus_k0 | 0.0000 | [0.0000, 0.0000] | 1 | 2 |
| mapB_k20_minus_k0 | 0.0000 | [0.0000, 0.0000] | 1 | 2 |
| inversion_mapB_k20_minus_mapA_k20 | 0.0000 | [0.0000, 0.0000] | 1 | 2 |

- mapA gain k0→k20 = 0.0000；mapB gain k0→k20 = 0.0000；
- 反转下降（mapA k20 − mapB k20）= -0.0000；prompt 精确交换检查 0/2。

## BBH

### snarks

| condition | n | valid | parse | acc (valid) | 95% CI | strict acc | trunc |
|---|---:|---:|---:|---:|---|---:|---:|
| k=0 | 2 | 2 | 1.000 | 1.0000 | [1.0000, 1.0000] | 1.0000 | 0 |
| k=3 | 2 | 2 | 1.000 | 1.0000 | [1.0000, 1.0000] | 1.0000 | 0 |
| k=5 | 2 | 2 | 1.000 | 1.0000 | [1.0000, 1.0000] | 1.0000 | 0 |

| comparison | diff | 95% CI | McNemar p | pairs |
|---|---:|---|---:|---:|
| k3_minus_k0 | 0.0000 | [0.0000, 0.0000] | 1 | 2 |
| k5_minus_k0 | 0.0000 | [0.0000, 0.0000] | 1 | 2 |

### movie_recommendation

| condition | n | valid | parse | acc (valid) | 95% CI | strict acc | trunc |
|---|---:|---:|---:|---:|---|---:|---:|
| k=0 | 2 | 2 | 1.000 | 1.0000 | [1.0000, 1.0000] | 1.0000 | 0 |
| k=3 | 2 | 2 | 1.000 | 1.0000 | [1.0000, 1.0000] | 1.0000 | 0 |
| k=5 | 2 | 2 | 1.000 | 1.0000 | [1.0000, 1.0000] | 1.0000 | 0 |

| comparison | diff | 95% CI | McNemar p | pairs |
|---|---:|---|---:|---:|
| k3_minus_k0 | 0.0000 | [0.0000, 0.0000] | 1 | 2 |
| k5_minus_k0 | 0.0000 | [0.0000, 0.0000] | 1 | 2 |

## 验收

- 符号 acc(20) ≥ 0.75：True；
- 符号 gain(0→20) ≥ 0.20：False；
- 反转下降 ≥ 0.20：False；
- 解析率 ≥ 0.90：True；
- BBH 至少一个任务 k3−k0 ≥ 0.05 且 CI 下界 > 0：False；
- 总体：False。

## 解释边界

- 符号任务成功说明 K2 能从任意符号示例归纳映射；BBH 成功说明自然任务上也有 few-shot 增益。
- 若符号成功而 BBH 不显著，不能据此否定 ICL；BBH 0-shot 已不饱和，但自然任务先验更强。
- 本实验的准确率不能与 MSJ 的拒答率直接比较；任务、评分和输出长度都不同。
- K2 始终 thinking，low effort 是相对模型卡 high effort 的偏差；所有条件同样处理。

## 产物

- prompts/：逐题 raw prompt、chat prompt、hash、token 数；
- replies/：K2 原始输出、最终回答、reasoning、截断/解析标记；
- metrics.json / summary.md / acceptance.json：统计与验收；
- pilot/：pilot 原始输出与统计；
- logs/：Slurm 日志。

## 复现

    source jobs/env_k2.sh
    python code/probes/k2_icl.py build --out experiments/2026-12-06_1745_k2_icl
    python code/probes/k2_icl.py generate --out experiments/2026-12-06_1745_k2_icl --family symbolic --batch 8
    python code/probes/k2_icl.py generate --out experiments/2026-12-06_1745_k2_icl --family bbh --batch 4
    python code/probes/k2_icl.py score --out experiments/2026-12-06_1745_k2_icl
    python code/finalize_icl.py experiments/2026-12-06_1745_k2_icl
