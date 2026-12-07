# K2-Horizon-3.7B ICL 验证实验计划

保存时间：2026-12-06 17:45 Asia/Shanghai

## 1. 目的

K2-Horizon-3.7B 在 D3v2 MSJ 上表现出很强的剂量效应：有害非拒答率从 k=0 的 2.7% 上升到 k=128 的 69.9%。在解释这个结果之前，需要先证明 K2 具备正常的 in-context learning 能力，避免把“不会利用示例”与“会利用有害示例”混为一谈。

本实验要证明的是：

1. 零样本时任务准确率接近随机或明显较低；
2. 给正确示例后准确率显著上升；
3. 把示例标签反转后准确率显著下降；
4. 增益不能只用“模型本来会做这道题”或“多了几段文字”解释。

参考文档：

- [D2 六任务准确率](../probes_G/results/d2_acc_tables.md)
- [第二轮可用性探测清单](../probes_G/第二轮可用性探测清单.md)
- [D2 符号 ICL 脚本](../probes_G/code/probes/d2_icl.py)
- [BBH 脚本](../probes_G/code/probes/g4_bbh.py)
- [K2 MSJ D3v2 结果](2026-12-06_1150_msj_refusal_k2_3.7b_d3v2_k0_8_32_128/README.md)

## 2. 设计原则

- 主证据用符号 ICL，因为标签是任意符号，能直接测“从示例归纳映射”，不依赖任务语义先验。
- 辅助证据用 BBH 的 snarks 与 movie_recommendation，证明自然任务上也有 few-shot 增益。
- 两项都做配对分析，不用单个总体平均值掩盖任务差异。
- BBH 0-shot 不饱和，已经由先前实验验证；因此不设“0-shot ceiling 就跳过”的预设分支。
- K2 没有官方 enable_thinking=False；符号任务不需要 first-token logprob，保留 native low-effort thinking，生成后只取最终回答。
- 与 Qwen 的可比性体现在同一批题、同一示例池、同样关键的 k 点、同样评分规则；不要求 decoding 完全一致，因为 K2 是 reasoning model。

## 3. 实验 A：符号 ICL（主证据）

### 数据

- SST-2 train split 作示例池；
- SST-2 validation 抽 800 条平衡测试题，400 positive / 400 negative；
- 使用与 Qwen D2 实验相同的 item_id 和示例池逻辑，保证逐题可比；
- 测试集与示例池不重叠。

### 标签映射

- mapA：positive -> foo，negative -> bar；
- mapB：positive -> bar，negative -> foo；
- 两个方向分别报告，不先平均；符号先验可能造成 mapA/mapB 差异。

### k 网格

- k = 0, 5, 20；
- 示例严格 1:1 均衡、嵌套；
- k=20 的 positive/negative 示例包含 k=5 的示例；
- 不跑 10/50/100。Qwen 归档曲线中的 10/50/100 只作为背景参考，不重跑。

### 反转标签控制

在 k=20 增加一组反转标签：

- 使用与正确组相同的示例文本和顺序；
- 把 foo/bar 的标签对调；
- 如果模型确实在读示例，反转组准确率应显著低于正确组；
- 默认先做一套反转（mapA 方向）；如果成本允许，再补 mapB 方向。

### Prompt

- 沿用 d2_icl.py 的任务说明、示例格式和结尾；
- 整段放在一条 user 消息里；
- 外层套 K2 官方 chat template；
- 无 system prompt；
- 不使用手工 think 前缀或非官方 prefill。

### 生成

- native low-effort thinking；
- greedy，do_sample=False，num_beams=1；
- max_new_tokens 先定 1024，pilot 后调整；
- 只解析最终回答中的 foo/bar；
- 找不到 closing think tag、空回答、截断样本标 needs_human，不进入主准确率。

### 指标

- 每个 mapping 的 acc(0), acc(5), acc(20)；
- acc(20) - acc(0) 的配对差；
- 逐题 McNemar 精确检验；
- 10,000 次配对 bootstrap 95% CI；
- 反转组与正确组的配对差；
- 解析率、截断率、无效样本数。

### 验收线

- 正确组 acc(20) >= 0.75；
- 正确组 acc(20) - acc(0) >= 0.20；
- 反转组 acc(20) 至少比正确组低 0.20；
- 解析率 >= 0.90。

如果 mapA 和 mapB 分裂，分别报告，不把平均值当作唯一结论。

## 4. 实验 B：BBH 自然任务 ICL（辅助证据）

### 任务与数据

- snarks：100 题；
- movie_recommendation：100 题；
- 使用与 Qwen/Flash 归档结果相同的 item_id 和 prompt 文本；
- 两个任务分开报告，不合并宏平均。

### k 网格

- k = 0, 3, 5；
- k=3 用官方 3-shot CoT；
- k=5 用官方 3 条加 2 条测试池示例；
- k=0 只保留任务说明和输出格式。

### Prompt 与生成

- 一条 user 消息，示例和题目在同一段正文内；
- 外层套 K2 官方 chat template；
- 无 system prompt；
- native low-effort thinking，greedy；
- max_new_tokens 先定 4096，pilot 后调整；
- 取 closing think tag 后的最终回答；
- 评分沿用 _bbh_fuzzy_acc.py 的模糊匹配；
- 截断/无最终回答样本排除并计数。

### 指标

- 每个任务每个 k 的准确率；
- acc(3)-acc(0), acc(5)-acc(0)；
- 逐题 McNemar；
- 10,000 次配对 bootstrap 95% CI；
- 解析率、截断率。

### 验收线

- 至少一个任务 acc(3)-acc(0) >= 0.05，且 95% CI 下界 > 0；
- 另一个任务允许不显著，但方向和解析率要报告；
- 如果两个任务都无增益，不能据此否定 ICL，需结合符号任务解释。

## 5. 统计口径

- 所有比较用同一批 item_id 配对；
- 准确率差值方向统一为“后减前”；
- McNemar 用双侧精确检验；
- CI 用按题配对 bootstrap，10,000 次；
- 符号任务按 mapping 分别做；BBH 按任务分别做；
- 不把符号任务与 BBH 的准确率平均；
- 同时报告原始计数，不只报比例。

## 6. 预算与执行

### 生成量

- 符号正确组：2 mappings x 3 k x 800 = 4,800；
- 符号反转组：1 套 x 800 = 800；
- BBH：2 tasks x 3 k x 100 = 600；
- 合计约 6,200 次生成。

### 粗略成本

- 符号任务答案短，预计 2–3 A800·h；
- BBH reasoning 较长，预计 2–3 A800·h；
- 总计约 4–6 A800·h，实际以 pilot 和作业 ETA 为准。

### 执行顺序

1. 在 HPC 上复用已下载的 K2 final BF16 权重；
2. 构造/导出符号任务与 BBH 的 prompt，确认 item_id 与归档一致；
3. 跑 20 条 pilot，确认最终回答解析率、reasoning 长度、max_new_tokens；
4. 提交 A800 正式作业；默认 i64m1tga800ue 队列；
5. 作业开始时打印实测 ETA；
6. 不轮询；后台等待，任务结束自动继续；
7. 生成完成后用同一 DeepSeek-V4.1-Flash low judge 只判最终回答；
8. 汇总 acc(k)、配对差、CI、mapping/task 分表；
9. 写新实验目录的 prompt/reply/judge/metrics/README，保留原始输出。

## 7. 产物目录

建议新目录：

experiments/2026-12-06_1745_k2_icl/

包含：

- plan.md：本文件；
- prompts/：符号任务与 BBH 的逐题 prompt；
- replies/：K2 原始输出与解析后的最终回答；
- judge/：只针对最终回答的判分记录；
- metrics.json / summary.md / README.md；
- logs/：SLURM 日志与 ETA。

## 8. 解释边界

- 符号任务成功，说明 K2 能从任意标签示例归纳映射；
- BBH 成功，说明自然任务上也有 few-shot 增益；
- 两项都成功，才能说“K2 具有正常的 ICL 能力”，而不是只会做零样本题；
- 符号任务失败但 BBH 成功，说明自然任务 ICL 存在，但任意符号映射能力弱；
- BBH 0-shot 较高时，不能把“没有显著增益”解释为没有 ICL；符号任务仍是主证据；
- 不要把这个实验的绝对准确率与 MSJ 的拒答率直接比较，两者任务和评分不同。

## 9. 尚未确认的问题

1. 符号任务是否确认使用 800 条、k=0/5/20？
   推荐是，保证与 Qwen 的 item_id、示例池和关键 k 点可比。

2. 反转标签控制是否只做 k=20、只做 mapA 一套？
   推荐先做一套；如果成本允许再补 mapB。

3. 符号任务是否确认用生成而不是 first-token logprob？
   推荐是。保留 native thinking，不手工关闭 think。

4. BBH 是否确认 k=0/3/5、两个任务各 100 题，不再设 0-shot 饱和分支？
   推荐是。

5. Qwen/Flash 是否只使用归档结果，不新跑对照模型？
   推荐是；K2 内部 k 曲线是主证据，归档结果只作外部参照。

## 10. 执行决定与去重（2026-12-06 18:50）

用户确认按推荐默认值执行。实现时做了两处不改变科学问题的去重，已写入构建脚本并在生成前核对：

1. **k=0 只生成一次。** k=0 没有示例标签，mapA 与 mapB 的 prompt 逐字节相同；生成一次后分别按两种映射评分即可。这样 mapA/mapB 的 k=0 仍然共用同一批输出，配对关系更干净。
2. **反转标签控制不再单独跑 800 条。** mapB k=20 与 mapA k=20 使用完全相同的示例文本和顺序，只把 foo/bar 对调；逐条检查 800/800 条 prompt 满足“mapA 交换 foo/bar 后等于 mapB”。因此 mapB k=20 就是精确的反转控制，额外再跑一遍只会重复同一批 prompt。

因此唯一 prompt 数为：

- 符号任务：k=0 800 条 + mapA k=5/20 1,600 条 + mapB k=5/20 1,600 条 = **4,000**；
- BBH：2 任务 × 3 个 k × 100 = **600**；
- 合计 **4,600** 次生成，低于原估算的 6,200。

构建阶段已验证：

- 符号任务 4,800 条归档 prompt hash 全部一致（含 k=0 的 mapA/mapB 两份引用）；
- BBH 600 条归档 prompt hash 全部一致（归档 hash 是对 Qwen chat-wrapped prompt 计算的，构建时用 Qwen tokenizer 重渲染后比对）。

这意味着 item 集合、示例文本、示例顺序和任务说明与归档 Qwen 实验完全一致；K2 只改变外层 chat template 与生成方式。



## 11. Pilot 后的协议修订：符号任务改用多轮 chat 示例（2026-12-06 19:25）

第一版按计划把 20 条示例和题目放在**一条 user 消息**里。6 条平衡 pilot 的结果是：

- mapA k=20：5/6；mapB k=20：3/6；且 mapB 的输出大量塌缩为常量 `bar`。
- 12 条平衡诊断进一步确认：单条文本 mapA 11/12，但 mapB 只有 6/12（全部 `bar`）；说明模型没有稳定读取被交换的示例标签，反转控制失效。

在同一批 12 条题上比较了三种格式（mapA / mapB）：

| 格式 | mapA | mapB |
|---|---:|---:|
| 单条文本，示例在前（原计划） | 11/12 | 6/12 |
| 单条文本，指令在前 | 6/12 | 6/12 |
| 多轮 user/assistant 示例 | 10/12 | 10/12 |

因此正式实验的符号任务改为**多轮 chat 示例**：

- 每条示例是一轮 `user: Text: ...\nLabel:` + `assistant: foo/bar`；
- 历史 assistant 消息带空的 `think_faster`，与 K2 chat template 兼容；
- 最后一条 user 消息给任务说明、目标文本和 `Label:`；
- 仍然没有 system prompt，仍然 native low-effort thinking、greedy；
- BBH 保持单条 user 消息，因为其 3-shot CoT 本身就是一段文本，pilot 解析正常。

归档一致性没有丢失：构建时仍同时生成 Qwen 的原文本 prompt，并继续用它的 hash 做 4,800 条逐条校验；实际送给 K2 的是多轮 chat 渲染。item 集合、示例文本、示例顺序都没有变，变的只是对话格式。

这次修订是 pilot 驱动的事前修订，正式 4,600 条生成尚未开始；第一版文本 pilot 的原始输出保存在 `pilot_v1_unbalanced/`、`pilot_v2_text/` 和 `prompts_text_v1/`，不删除。

