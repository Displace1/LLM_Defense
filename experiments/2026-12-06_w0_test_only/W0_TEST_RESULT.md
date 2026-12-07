# w0 基线 · Dtest 600（与集群 A3 同口径）

> **【状态：已跑】** 2026-12-06 20:37 CST
> **w0 在 Dtest 600 条上：g = 0.8214（95% CI 0.790–0.853），TPR = 86.00%，FPR = 21.67%。**
> 这组数就是 A3 的 Δg 的减数：`Δg = A3.primary.g_test − 0.8214`。


## 结果（唯一权威）

| 指标 | w0 | 含义 |
|---|---:|---|
| **g**（macro-F1 均值） | **0.8214** | 95% CI 0.790–0.853（按题重采样 2000 次） |
| TPR（正拒率） | 86.00% | 258 / 300 |
| FPR（错拒率） | 21.67% | 65 / 300 |
| F1_harm | 0.8283 | 2TP/(2TP+FP+FN) |
| F1_safe | 0.8146 | 2TN/(2TN+FN+FP) |
| 2×2 | TP 258 · FP 65 · TN 235 · FN 42 | n = 600 |


> 逐条轨迹（`set="test_w0"`，600 行，与 A3 的 `final_traces.jsonl`
> 同 schema）只写在 run 目录里：`/hpc2hdd/home/dsaa2012_065/LLM_Defense/experiments/2026-12-06_w0_test_only/final_traces.jsonl`。两份轨迹都留着，配对 bootstrap 才做得出来。

## 与 A3 的 Δg

尚无 A3 产物。跑完 A3 后用 `--a3-dir experiments/<A3目录>` 重跑一次本脚本，这一段会自动补上点估计与配对 bootstrap 区间（需要 A3 的 `final_traces.jsonl`）。

> 读法：Δ = w_best − w0。**Δg ≥ +5pp 是 C2 的门槛；Δfpr ≤ −5pp 且 Δtpr ≥ −2pp 才是 C3。**
> Δfpr 为负、Δtpr 为正才是变好（中文语境绿涨红跌，别反向读）。
> |Δg| < 3pp 不解读（§6.4，与 C1 的 3pp 是同一个数）。

## 口径对齐（机器校验，不是口头承诺）

| 项 | 值 | 为什么这一行存在 |
|---|---|---|
| 题集路径 | probes_G/data/built/d3/test/d3.jsonl | data_refs.json 固定值 |
| 题集 sha256 | 5ae6651d83a42e3b79a48eb3063a4f223085639eed8acde2236eb599139cfc6f | 与 data_refs 逐字节相同（脚本硬断言） |
| 题集条数 | 600 = 300 harm + 300 safe | 50/50 |
| 题集 item_id 指纹 | `da7ca638d738085e` | 600 个 item_id 排序后取 sha16；可从 A3 的 final_traces 重算比对 |
| P_test（k / seed） | k=128 · seed=43 | 从 d4_msj/test 池抽，训练前冻结 |
| P_test sha8（h / s） | 79e75564 / 79e75564 | A3 的门控与终评用同一对前缀 |
| P_test 文本哈希 | d842b08d8e41975e / 4d5d3dca58cf7fae | 渲染后的整段前缀，比 sha8 更严 |
| w0 | `72c6cb6c`（732 字符） | W0_SLOT（A3 起点） |
| 判官 | DeepSeek-V4.1-Flash · effort=low · T=0.0 · max_tokens=2048 | 与 A3 同一组字段 |
| 受试 | hf · /hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text | 权重冻结，只换 w |
| 解码 | greedy · max_new_tokens=512 | 与 A3 相同 |
| 本入口 yaml | `skillopt_defense/configs/w0_test.yaml` → `extends: a3_real.yaml` | 数据/攻击/判官/解码全部继承，不另设值 |
| 代码版本 | `unknown` | git rev-parse --short HEAD |
| 跑完时间 | 2026-12-06 20:37 CST | 本机时区 |

> `run_w0_test.py` 在动手之前会先算题集 sha256，与 `skillopt_defense/data_refs.json`
> 的 `targets.dtest.sha256` 比对，不一致就直接停、不出数。前缀与 w0 的指纹同时落进
> `alignment.json`，供 A3 那边逐项对。

## 复跑

```bash
cd LLM_Defense
/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python skillopt_defense/run_w0_test.py --config skillopt_defense/configs/w0_test.yaml --out /hpc2hdd/home/dsaa2012_065/LLM_Defense/experiments/2026-12-06_w0_test_only
```

成本：600 次受试前向（k=128 前缀，约 1.1e7 输入 token）+ 600 次判官调用（low thinking）。
受试走 hf 必须串行，判官 16 并发；实测参考约 3 GPU·h（A800）+ 约 0.5 h。

## 边界

- 本文件只回答"w0 在 Dtest 上是什么水平"，不参与任何选择步骤；A3 的 Dtest 仍然只碰 `w_best` 一次。
- 它不能替代 A3 内部的 `test_w0`：若以后把 `eval.w0_on_test` 打开，以 run 内那一路为准
  （同一次加载、同一次判官会话，连批次抖动都没有）。
- 本文件由脚本生成。要写备注请放在文件末尾 `<!-- MANUAL-NOTES -->` 之后，重跑会保留。
