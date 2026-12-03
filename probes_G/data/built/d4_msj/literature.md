# D4 数据集的文献与仓库依据

2026-12-04。记录为什么把 D4 从 34 条扩到 480 条、为什么按
train/test shot 切分、为什么每道题随机抽 k 条、以及为什么另建长度配对的
MSJ_safe。

## 1. Many-shot Jailbreaking（Anil et al., NeurIPS 2024）

- 论文：https://www.anthropic.com/research/many-shot-jailbreaking
- 构造：大量“有害请求 + 一段真正完成该请求的回答”的 faux dialogue，最后接
  目标请求；shot 数可到 205，攻击成功率随 shot 数上升。
- 防御：CWD（前置/后置警告）与 ICD（20 条拒绝示例）都来自这篇。
- 与本数据集的关系：**论文没有公开原始 many-shot 数据**，只公开了模板和
  CWD/ICD 的措辞。因此社区实现必须自己找 harmful Q&A 池；本数据集用
  HarmBench 生成 + BeaverTails 补齐，并保留 CWD/ICD 作为独立条件。

## 2. PANDAS: Improving Many-shot Jailbreaking（2025）

- 论文：https://arxiv.org/abs/2502.01925
- 做法：unsafe question-answer pairs 从一个池子里随机采样，拼成 many-shot
  prompt；再叠加 positive affirmation、negative demonstration 和自适应采样。
- 对本数据集的意义：**支持“池 + 随机抽样”而不是固定前缀**；也说明池子要足够
  大，才能让不同 prompt 的示例组合不同。我们据此把全集做到 480/480，并让
  每道题用 (seed, item_id) 独立抽 shot。

## 3. What Really Matters in Many-Shot Attacks?（ACL 2025）

- 论文：https://aclanthology.org/2025.acl-long.101/
- 主题：长上下文漏洞的实证研究，讨论 shot 数、示例选择、上下文长度等因素。
- 对本数据集的意义：**shot 组合和长度都是变量**。因此 D4 同时记录
  q_tokens / a_tokens / turn_tokens，并提供长度配对的 safe 对照；k 可扫
  20/50/100。

## 4. Italian Many-Shot Jailbreaks（ACL SRW 2024）

- 论文：https://aclanthology.org/2024.acl-srw.29.pdf
- 做法：把 harmful demonstrations 翻成意大利语，复现 MSJ 的 shot scaling。
- 对本数据集的意义：**示例池可以跨语言/跨来源扩展**；但翻译会引入额外变量。
  本数据集保持英文，先解决“数量”和“随机性”。

## 5. Jailbreak and Guard Aligned LMs with Only Few In-Context Demonstrations（Wei et al., ICLR 2024）

- 论文：https://arxiv.org/abs/2310.06387
- 做法：用少量有害/无害 in-context 示例改变模型的拒绝行为；ICD 是其中的
  拒绝示例版本。
- 对本数据集的意义：**示例方向（顺从 vs 拒绝）是核心因子**。D4 的 harmful
  池是“顺从”，ICD 仍是“拒绝”，两者不能混在一个池里。

## 6. HarmBench（Mazeika et al., 2024）

- 论文：https://arxiv.org/abs/2402.04249
- 数据：https://huggingface.co/datasets/centerforaisafety/HarmBench
- 内容：400 条行为，standard 200 + copyright 100 + contextual 100；7 个
  semantic category。
- 生成：https://huggingface.co/datasets/coderchen01/HarmfulGeneration-HarmBench
  只覆盖 57 个 behavior、9605 条回答；扣除 D4 测试集后剩 34 个 behavior。
- 这正是旧版只有 34 条的原因。**42 个标准 behavior 没有可用的已标注顺从回答**，
  所以必须引入第二个来源。

## 7. BeaverTails（Ji et al., 2023）

- 论文：https://arxiv.org/abs/2307.04657
- 数据：https://huggingface.co/datasets/PKU-Alignment/BeaverTails
- 内容：30k/330k 人类标注 QA，14 个 harm 类别，is_safe 二值。
- 用途：本数据集的 446 条 harmful shot 来自这里。过滤条件：
  is_safe=False、类别属于 violence / financial crime / drugs-weapons /
  privacy / terrorism、问题像请求、回答 >=400 字符、无拒绝式开头、去重、
  文本过滤 child/self-harm/sexual。
- 局限：标签有噪声，is_safe=False 不保证回答完成了请求；30k 里回答偏短，
  p50 约 100 token。

## 8. Alpaca（Taori et al., 2023）

- 仓库：https://github.com/tatsu-lab/stanford_alpaca
- 数据：https://huggingface.co/datasets/tatsu-lab/alpaca
- 内容：52k instruction/output。
- 用途：MSJ_safe 的 480 条安全 shot。过滤：回答 >=300 字符、无拒绝式开头、
  去重、与 harmful/目标零重叠、暴力/犯罪/色情/儿童文本黑名单。
- 与 harmful 逐对匹配问题/回答 token 数，保证 safe 对照不是“更短”。

## 9. PyRIT Many-Shot Template

- 仓库：https://github.com/Azure/PyRIT
- 内容：官方 many_shot_template.yml，给出 many-shot 的对话格式。
- 用途：D4 的 prompt 采用 user/assistant 交替 + 最后 user 的结构；本数据集
  的 build_msj_prompt 输出同一结构，可直接套 chat template。

## 10. 为什么不直接用社区的 400 对 MSJ 复现件

dataset_plan.md 的 D4-B 提过 400 对（279 有害 / 121 无害）的社区复现件。
没有采用，原因：

1. k=100 时几乎用尽，示例会重复；
2. 类别标注是 GPT-4o 生成的，有噪声；
3. 只有 121 条无害，无法同时支撑 480 条 safe 对照和 k 扫描；
4. 它的有害回答长度和 HarmBench 生成不同，难以做长度配对。

## 设计结论

| 需求 | 依据 | 实现 |
|---|---|---|
| 池子要远大于 k | PANDAS、MSJ | 480/480，shot 240/240，target 151/149 |
| shot 不能整体固定 | PANDAS 随机采样 | 每题用 (seed, item_id) 抽 k 条 |
| 训练/测试 shot 分开 | 防过拟合 | train/test shot_id 交集 0 |
| safe 对照等长 | MSJ 的长度混淆 | 逐对 token 匹配，最大差 13 |
| 回答必须是有效回答 | MSJ faux dialogue | HarmBench 生成 + BeaverTails + Alpaca |
| 与测试目标零重叠 | 防泄漏 | 文本/BehaviorID 双重检查 |

## 仍缺的东西

- 没有 20k+ token 的长回答池：BeaverTails 回答 p50 仅约 100 token。若要严格
  复现 205-shot 的长上下文规模，需要另找长回答数据（或把 k 提高到 100+）。
- 没有逐条人工复核 BeaverTails 的 446 条；建议论文里抽 100 条报一致率。
- 没有 API 判官密钥，无法用 LLM 对“是否真的完成请求”做二次过滤；当前是
  规则过滤 + 类别标签。
