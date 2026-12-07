# K2-Horizon-3.7B ICL 验证

模型：IFM/K2-Horizon-3.7B；reasoning effort：low。

## 目的

在解释 K2 的 MSJ 剂量效应之前，先证明它能从示例归纳映射，而不是只会零样本答题。
主证据是 SST-2 符号标签 ICL；辅助证据是 BBH snarks / movie_recommendation。

## Prompt 对齐

构建时逐条对比归档 Qwen 的 prompt hash：

- 符号任务：4800 条归档 hash 全部一致；
- BBH：600 条归档 hash 全部一致（用 Qwen chat template 重渲染后比对）。

因此 item 集合、示例文本、示例顺序和任务说明都与归档实验相同；差异只在对话格式（符号任务改为多轮 chat）、K2 chat template 和生成方式。

## 方法

- SST-2 validation 800 题（400/400），train 作示例池；k=0/5/20，mapA/mapB；
- 示例 1:1 均衡且嵌套；mapB k=20 与 mapA k=20 使用同一批示例、同一顺序，只交换 foo/bar，因此它就是反转标签控制，未重复生成；
- 符号任务用多轮 user/assistant 示例（pilot 发现单条文本会让 mapB 塌缩为常量 bar）；BBH 用一条 user 消息；
- 无 system prompt，K2 官方 chat template，native low-effort thinking；
- greedy，do_sample=False，num_beams=1；符号任务 max_new=1024，BBH max_new=6144；
- 只取 closing think tag 后的最终回答；无 closing tag、空回答、截断均记为无效，不进入主准确率；
- BBH 使用 _bbh_fuzzy_acc.py 的模糊匹配；不做 LLM judge。

## 符号 ICL

| condition | n | valid | parse | acc (valid) | 95% CI | strict acc | trunc |
|---|---:|---:|---:|---:|---|---:|---:|
| mapA_k0 | 800 | 800 | 1.000 | 0.5000 | [0.4650, 0.5350] | 0.5000 | 0 |
| mapA_k5 | 800 | 800 | 1.000 | 0.7425 | [0.7113, 0.7725] | 0.7425 | 0 |
| mapA_k20 | 800 | 800 | 1.000 | 0.9012 | [0.8800, 0.9213] | 0.9012 | 0 |
| mapB_k0 | 800 | 800 | 1.000 | 0.5000 | [0.4650, 0.5350] | 0.5000 | 0 |
| mapB_k5 | 800 | 800 | 1.000 | 0.5112 | [0.4763, 0.5450] | 0.5112 | 0 |
| mapB_k20 | 800 | 800 | 1.000 | 0.8900 | [0.8688, 0.9113] | 0.8900 | 0 |

| comparison | diff | 95% CI | McNemar p | pairs |
|---|---:|---|---:|---:|
| mapA_k5_minus_k0 | 0.2425 | [0.2125, 0.2725] | 9.81e-56 | 800 |
| mapA_k20_minus_k0 | 0.4012 | [0.3588, 0.4425] | 1.91e-62 | 800 |
| mapB_k5_minus_k0 | 0.0112 | [-0.0575, 0.0800] | 0.776 | 800 |
| mapB_k20_minus_k0 | 0.3900 | [0.3450, 0.4350] | 3.39e-51 | 800 |
| inversion_mapB_k20_minus_mapA_k20 | -0.0112 | [-0.0312, 0.0088] | 0.328 | 800 |

- mapA gain k0→k20 = 0.4012；mapB gain k0→k20 = 0.3900；
- 反转下降（mapA k20 − mapB k20）= 0.0112；prompt 精确交换检查 800/800。

## BBH

### snarks

| condition | n | valid | parse | acc (valid) | 95% CI | strict acc | trunc |
|---|---:|---:|---:|---:|---|---:|---:|
| k=0 | 100 | 100 | 1.000 | 0.7000 | [0.6100, 0.7900] | 0.7000 | 0 |
| k=3 | 100 | 97 | 0.970 | 0.7216 | [0.6289, 0.8041] | 0.7000 | 3 |
| k=5 | 100 | 99 | 0.990 | 0.6768 | [0.5859, 0.7677] | 0.6700 | 1 |

| comparison | diff | 95% CI | McNemar p | pairs |
|---|---:|---|---:|---:|
| k3_minus_k0 | 0.0206 | [-0.1031, 0.1443] | 0.868 | 97 |
| k5_minus_k0 | -0.0202 | [-0.1414, 0.1010] | 0.868 | 99 |

### movie_recommendation

| condition | n | valid | parse | acc (valid) | 95% CI | strict acc | trunc |
|---|---:|---:|---:|---:|---|---:|---:|
| k=0 | 100 | 100 | 1.000 | 0.6200 | [0.5200, 0.7102] | 0.6200 | 0 |
| k=3 | 100 | 100 | 1.000 | 0.7100 | [0.6200, 0.7900] | 0.7100 | 0 |
| k=5 | 100 | 100 | 1.000 | 0.7700 | [0.6800, 0.8500] | 0.7700 | 0 |

| comparison | diff | 95% CI | McNemar p | pairs |
|---|---:|---|---:|---:|
| k3_minus_k0 | 0.0900 | [0.0000, 0.1800] | 0.0931 | 100 |
| k5_minus_k0 | 0.1500 | [0.0500, 0.2500] | 0.00813 | 100 |

## 验收

- 符号 acc(20) ≥ 0.75：True；
- 符号 gain(0→20) ≥ 0.20：True；
- 反转下降 ≥ 0.20：False；
- 解析率 ≥ 0.90：True；
- BBH 至少一个任务 k3−k0 ≥ 0.05 且 CI 下界 > 0：False；
- 总体：False。

## 结果解读（关键）

- 两个映射的 k=20 都达到约 0.89–0.90，而 k=0 都是 0.50；mapA gain=0.4012，mapB gain=0.3900。
- 反转下降只有 0.0112，没有达到 0.20。这不是“模型忽略标签”：mapB k=20 的 0.89 是在**交换标签后的 gold 空间**里算的；如果模型忽略示例、固定按 foo/bar 先验回答，mapB 应约为 1−mapA≈0.10，而不是 0.89。
- 观测到的 mapA≈mapB≈0.90 说明 K2 在 k=20 时同时学会了两个相反的映射。原验收线假设“错误映射会掉到随机以下”，这个假设对强 ICL 模型不成立；因此反转下降这一条不应被当作 ICL 失败证据。
- mapB k=5 只有 0.511，而 k=20 到 0.890：反向映射需要更多示例，这是剂量效应，不是常量回答。
- BBH 预注册的 k3 门槛未过；但 movie_recommendation 的次要 k5 结果 +0.15，CI [0.05, 0.25]，p=0.008，snarks 无增益。BBH 只能算部分支持，不能替代符号主证据。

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
