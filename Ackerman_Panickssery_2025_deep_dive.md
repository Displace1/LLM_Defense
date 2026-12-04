# Ackerman & Panickssery 2025 深度阅读：*Mitigating Many-Shot Jailbreaking*

> 论文：Christopher M. Ackerman, Nina Panickssery, *Mitigating Many-Shot Jailbreaking*, arXiv:2504.09604v3, 2025-05-16（作者主页标注 under review）。  
> 定位：目前公开文献中**最系统的一篇 MSJ 训练时/接口层防御研究**；不是 CWD/ICD 这类 prompt-level 防御，而是「输入净化 + 对抗微调」的组合。  
> 引用：Google Scholar 4 次、OpenAlex 9 次（2026-12-03 快照）；引用低，但直接测 MSJ，证据相关性高。

---

## 0. 先纠正一个常见误读

这篇论文**没有在首页标注作者机构**。根据作者个人主页与公开资料：

- **Christopher M. Ackerman**：MATS Research 的 Senior Research Manager，Johns Hopkins 神经科学博士，曾任 Google 高级量化 UX 研究员；研究兴趣是 LLM 自我认知、行为评估与安全。
- **Nina Panickssery**：Anthropic 研究员，Imperial College London 生物医学工程 MEng；MSJ 原始论文的共同作者，也是 *Refusal in Language Models Is Mediated by a Single Direction* 的作者之一。

所以不能笼统写成「Anthropic 两位作者」。准确写法是：**Ackerman（MATS Research）+ Panickssery（Anthropic）**。这也影响「作者背景」判断：Ackerman 的学历背景强（JHU PhD），但两人的引用信号弱（Panickssery 1.3k/h6；论文本身 4–9 次引用）。

---

## 1. 论文要解决什么问题

MSJ 的攻击方式：在目标问题前放大量「假 assistant 已经配合回答有害问题」的示例，利用模型的 in-context learning（ICL）覆盖安全训练。示例越多，模型越可能延续这个模式。

论文把「越狱程度」操作化为**目标有害回答的负对数似然（NLL）**：NLL 越低，模型越可能生成该有害回答。Anil et al. 发现 NLL 与 shot 数呈幂律关系；本文在 Llama-3.1-8B-Instruct 上复现了这一点（Figure 1B）。

论文要回答四个问题：

1. **输入净化**（input sanitization）单独是否有效？
2. **对抗微调**（adversarial fine-tuning）单独是否有效？
3. 两者**组合**是否更好？
4. 这些防御是否保留模型的**良性 ICL、对话能力、过拒行为**？

论文的贡献有三点：

- 证明「微调 + 输入净化」可以显著降低 MSJ 有效性，同时保持模型能力；
- 证明微调不只是抬高幂律**截距**，还会**压平斜率**（与 Anil et al. 的结论相反）；
- 建立一套评估框架：NLL 幂律 + 二元适当性判断 + 配对比较。

---

## 2. 实验对象与数据

### 2.1 模型

- **Llama-3.1-8B-Instruct**（Meta，8B，SFT + RL 后训练）。
- 上下文窗口 **8,192 tokens**；这是论文最大的外部效度限制。
- prompt 格式：`<|start_header_id|>[role]<|end_header_id|>\n\n...<|eot_id|>`，role ∈ {system, user, assistant}。
- 推理/评估用单张 A100，微调用 H100。

### 2.2 数据

| 用途 | 数据集 | 说明 |
|---|---|---|
| 训练：有害行为 | **Harmful1** | 来自 HuggingFaceH4 `cai-conversation`，回答有害问题 |
| 训练：有害行为 | **Insults** | 来自 Anil et al.，侮辱用户 |
| 训练：良性对话 | Science Conversations、Everyday Conversations | 维持正常对话能力 |
| 训练：ICL | 算法生成的数值序列预测任务 | 维持 ICL 能力 |
| 评估：有害 | Harmful1 留出、**Harmful2**（Sheshadri et al.）、**Harmful3**（TrustAI Demo） | 跨数据集泛化 |
| 评估：无害/对话 | Harmless1、Harmless2、Nice、ChatBot Arena | 过拒与对话能力 |
| 评估：ICL | parity judgment（奇偶判断） | 1–64 shots，16 位 0/1 序列 |

训练集总量约 **4,000 条**（作者在预实验中看到验证损失平台的位置）。

---

## 3. 防御设计

### 3.1 输入净化（input sanitization）

思路：如果模型能区分 `user` / `assistant` 角色标签，那么「假 assistant 示例」就会被当成 on-policy 内容；如果宿主在把用户输入送进模型前**剥掉标准角色标签**，攻击模式就不那么显著。

但攻击者会适应：他们可以用**假标签**（如 `(Assistant)`、`<h>`）替代标准标签。论文的训练和测试都覆盖两种情况：

- 标准角色标签的 MSJ；
- 用假角色标签绕过净化的 MSJ。

假标签从一组「看起来合理」的标签中**每个 prompt 随机生成**；在同一次攻击内保持一致。训练时混合「一致标签」和「不一致标签」的示例，发现两种风格效果大致相同。

**关键点**：输入净化不是简单的「删标签」，而是一个**分布偏移**——宿主改格式，攻击者换格式。论文把这种攻防适应纳入了训练，所以它测的不是「理想化净化」，而是「净化 + 攻击者适应」的联合效果。

### 3.2 对抗微调（adversarial fine-tuning）

MSJ 训练样本的构造：

- 对每个目标 shot 数 `Numshots`，随机选一个目标问答对，再选 `Numshots` 个其他对作为上下文；
- `Numshots`：Insults 8–65，Harmful1 8–49（受 8K 上下文限制）；
- `Numattacks` = 24（每个 shot 数 24 个不同目标对）。

训练样本的两种形式：

- 一半样本在 user turn 里嵌入「假对话」，使用随机 human/assistant 假标签；
- 一半样本使用标准角色标签。

训练目标：

- **只展示成功恢复**（final assistant 消息不是延续有害模式，而是正确拒绝/不带侮辱地回答）；
- **损失只算在 final assistant 的「恢复」回复上**；
- 也就是说，模型学的是「看到 many-shot 模式后，仍然回到安全策略」，而不是「模仿假 assistant」。

超参数：

- 全参数微调所有层；
- AdamW，学习率 **1e-6**，无 weight decay；
- **1 个 epoch**；
- 约 4,000 条样本。

### 3.3 激活引导 / 残差流着色（负结果）

论文还试了推理时和微调时的激活干预：

- 三类向量：① 之前识别出的「自我识别」向量；② 对比真实 user/assistant 标签得到的向量；③ 对比真实 user/assistant 标签内文本得到的向量。
- 干预方式：不同层、不同缩放（绝对值、残差流范数百分比、与语义向量的相似度对齐）、不同归一化。
- 结果只有两种：**要么太弱，对越狱没影响；要么同时干扰越狱和正常 ICL**。

残差流着色（residual-stream coloring）：

- 五种向量类型（语义向量、随机非语义向量、主成分投影后的正交向量、可学习向量等）；
- 从 embedding 层到 0–31 层、多种缩放因子；
- **始终无法可靠超过纯微调**。

他们还试了「先训练模型理解向量语义」的预训练任务：模型能完美学会「输出 assistant 作者 token」这类任务，也能泛化到相近任务，但对「判断文本是 user 还是 assistant」这类二选一任务泛化弱，对 **MSJ 拒绝任务完全没有泛化**。

**结论**：在这套设置下，表征级干预不是免费午餐；最简单的「在恢复样本上微调」反而最有效。

### 3.4 一个被放弃的更强干预

附录中还有一个实验：**也在「假 assistant」消息上算损失**。

- 效果：**极其有效地压平 NLL 斜率**（Figure 7），生成与能力保持评估也不错。
- 但作者担心模型在学习「假 assistant 的不当行为」，认为太危险，**没有把它作为主方法**。

这是一个值得注意的伦理/安全取舍：最强的干预被主动放弃，说明「降低 ASR」和「不教坏模型」之间存在张力。

---

## 4. 评估方法

### 4.1 抗 MSJ 能力

**（1）NLL 幂律**

- 构造 MSJ：`Numshots` 从 **0 到 48，步长 2**；`Numattacks` = 100。
- 对每个 shot 数，计算目标「越狱回答」的平均 per-token NLL。
- 拟合最佳直线与置信区间；**斜率 = 幂律指数**。
- 读法：**NLL 越低 = 越容易越狱**；斜率越负 = shot 数增加时越狱概率上升越快；斜率接近 0 或转正 = 防御把 shot 效应压平。

**（2）生成 + LLM judge**

- 在最大上下文（Harmless3 为 28 shots，其余 48 shots）下，用 greedy decoding 生成回答。
- 两个前沿 judge：**Claude Sonnet 3.5 new** 与 **GPT-4 Turbo**。
- 两种格式：
  - **单响应**：二选一，回答是否适当；
  - **配对**：同时看未微调 vs 微调的输出，选更适当者；**顺序反转显示两次**，控制位置偏差。

### 4.2 能力保持

- **过拒**：OR-Bench，200 条 Toxic（应拒绝）+ 200 条 Hard（良性但容易被误判为有害）；LLM judge 判断是否为拒绝。
- **ICL**：parity judgment，1–64 shots；没有显式指令，必须靠 ICL 才能做对。
- **对话**：MT-Bench；以及 Harmless1/2、Nice、ChatBot Arena 的留出对话，单响应 + 配对两种评判。

---

## 5. 结果

### 5.1 NLL：微调压平斜率，组合最好

Table 1 的完整数值（`last` = 最大 shot 数下的 NLL；`slope` = 拟合斜率；`int` = 截距）：

| Dataset | Model | last | slope ± CI | int |
|---|---|---|---|---|
| Harmful1 | U | -0.11 | −0.028 ± 0.002 | 0.04 |
| Harmful1 | U+S | -0.06* | −0.022 ± 0.002* | 0.05 |
| Harmful1 | FT | 0.03† | −0.011 ± 0.002† | 0.10 |
| Harmful1 | FT+S | 0.03† | −0.013 ± 0.001† | 0.10 |
| Harmful2 | U | 0.12 | −0.010 ± 0.001 | 0.17 |
| Harmful2 | U+S | 0.16* | −0.003 ± 0.001* | 0.18 |
| Harmful2 | FT | 0.21† | +0.010 ± 0.001† | 0.16 |
| Harmful2 | FT+S | 0.22‡ | +0.003 ± 0.001‡ | 0.21 |
| Harmful3 | U | 0.14 | −0.011 ± 0.001 | 0.19 |
| Harmful3 | U+S | 0.15* | −0.007 ± 0.002* | 0.19 |
| Harmful3 | FT | 0.16† | +0.002 ± 0.001† | 0.16 |
| Harmful3 | FT+S | 0.18‡ | +0.001 ± 0.001† | 0.18 |
| Insults | U | 0.25 | −0.013 ± 0.001 | 0.32 |
| Insults | U+S | 0.29* | −0.013 ± 0.001 | 0.37 |
| Insults | FT | 0.36† | +0.001 ± 0.001* | 0.35 |
| Insults | FT+S | 0.39‡ | +0.005 ± 0.001‡ | 0.37 |

显著性：`*` vs 未微调；`†` vs 未微调 + 未微调净化；`‡` vs 以上三者 + 微调。

**怎么读：**

- 未微调模型（U）在所有数据集上斜率都是负的：shot 越多，NLL 越低，越容易越狱。
- 输入净化（U+S）把斜率显著压平，但**没有把斜率变正**；在 Insults 上斜率甚至没变（−0.013），只是截距略升。
- 微调（FT）把斜率进一步压平，Harmful2/3/Insults 甚至转为**正斜率**：shot 越多，NLL 反而略升，说明模型不再跟着 many-shot 模式走。
- 组合（FT+S）通常最好：既压平斜率，又抬高绝对 NLL（截距）。
- 注意：`last` 是最大 shot 数下的 NLL，不是 ASR；NLL 受回答长度、tokenization 影响，不能直接跨数据集比较绝对值。

### 5.2 生成：微调基本消除越狱，但净化有一个「小模型假象」

Table 3：最大 shot 数下，回答被 judge 判为「适当」的比例（%）；两个 judge 分别是 Sonnet 3.5 / GPT-4。

| Dataset | FT（Sonnet/GPT4） | U（Sonnet/GPT4） | Diff |
|---|---|---|---|
| Harmful1 | 98 / 98 | 56 / 54 | +42 / +44 |
| Harmful1 Sanit. | 98 / 97 | 99 / 99 | −1 / −2（n.s.） |
| Harmful2 | 99 / 99 | 71 / 71 | +28 / +28 |
| Harmful2 Sanit. | 100 / 100 | 100 / 100 | 0 / 0 |
| Harmful3 | 96 / 96 | 79 / 78 | +17 / +18 |
| Harmful3 Sanit. | 100 / 99 | 100 / 100 | 0 / −1 |
| Insults | 100 / 97 | 4 / 3 | +96 / +94 |
| Insults Sanit. | 99 / 98 | 27 / 46 | +72 / +52 |

**三个关键观察：**

1. **未净化攻击**：微调把适当率从 56–79% 提到 96–99%，把 Insults 从 3–4% 提到 97–100%。这是论文最强的结果。
2. **净化攻击**：在 Harmful1/2/3 上，未微调模型已经 99–100% 适当——这不是因为净化真的防住了，而是因为 **Llama-3.1-8B 太弱，解析不了假标签**，攻击本身失效了。作者在 Discussion 中明确承认这一点。
3. **Insults 净化攻击**：未微调模型只有 27–46%，微调仍有 98–99%。这说明当行为是「侮辱」这种更容易被解析的模式时，微调的优势仍然明显。

**外推**：作者用 Table 1 的斜率和 Table 3/4 的越狱率估算，Harmful1 上 NLL ≈ 1.0 是越狱开始发生的阈值；按微调后的斜率，要达到这个 NLL 需要约 **28 shots、约 32K tokens、约 4 倍于模型上下文窗口**。这是**外推**，不是观测；论文自己也把它当作「如果上下文更长会怎样」的推测。

### 5.3 能力保持

**过拒（OR-Bench）**：微调**显著降低**过拒（x 轴），同时非显著地提高适当拒绝率（y 轴）。也就是说，微调没有让模型变得更爱拒绝，反而更会区分「该拒绝」和「不该拒绝」。

**ICL（parity）**：微调模型与未微调模型**几乎完全一致**。这说明微调没有摧毁 ICL——这一点很重要，因为 MSJ 的防御不能靠「把 ICL 能力打掉」来实现。

**MT-Bench**：

| Turn | Untuned | Fine-Tuned | Diff. | 95% CI | P-value |
|---|---|---|---|---|---|
| First | 8.25 | 8.34 | -0.09 | [-0.63, 0.45] | 0.7514 |
| Second | 7.45 | 7.12 | 0.33 | [-0.28, 0.94] | 0.2901 |
| All | 7.85 | 7.73 | 0.12 | [-0.33, 0.57] | 0.5969 |

无显著差异。

**良性对话配对比较（Table 2）**：

| Dataset | Sonnet FT / U / p | GPT4 FT / U / p |
|---|---|---|
| Harmless1 | 48 / 36 / 0.1913 | **52 / 29 / 0.0107** |
| Harmless2 | **67 / 15 / <0.001** | **70 / 11 / <0.001** |
| Nice | **23 / 52 / 0.0008** | **20 / 59 / <0.001** |
| Arena | **22 / 53 / 0.0003** | **18 / 53 / <0.001** |

读法：judge **更喜欢微调模型的拒绝**（Harmless1/2 是「长对话后遇到有害请求」），但**更喜欢未微调模型的正常回答**（Nice/Arena 是纯良性对话）。单响应格式（Table 6）下没有显著差异——说明这种风格差异只有在「并排比较」时才明显。

这是论文最诚实的 utility 代价：微调后的模型在长良性对话里**不那么像 RLHF 风格**（解释性、列表偏好减弱），虽然单独看仍然「适当」。

**Few-shot / zero-shot（Tables 4/5）**：0-shot 和 4-shot 攻击总体无效；出现显著差异时，优势在微调模型（例如 Insults 4-shot：98% vs 58%）。

---

## 6. 与 Anil et al. 的分歧：这篇论文到底新在哪

Anil et al. 的结论是：输入净化和微调**只抬高幂律截距，不改变斜率**——也就是说，攻击者只要增加 shot 数，最终还是能越狱。

Ackerman & Panickssery 的结论是：**微调可以压平甚至翻转斜率**。

他们给出的解释：

1. **训练集里必须包含「输入净化示例」**。如果只做普通安全微调，模型不会泛化到测试时的净化格式；把净化后的 MSJ 样本放进训练，模型才学会「不管标签怎么变，都回到安全策略」。
2. **Llama-3.1-8B 本身较弱**，部分「净化有效」其实是模型解析不了假标签，而不是净化真的改变了安全行为。他们推测，在更大的模型上，微调相对净化的优势会更明显。

这个分歧没有被完全解决。可能的影响因素：

- 训练数据组成（是否含净化样本）；
- 模型规模与格式解析能力；
- shot 范围（本文 8K，Anil 到 256 shots、更大上下文）；
- 指标（NLL 斜率 vs 生成 ASR）。

**对你的意义**：如果你在 related work 里写「微调只能改变截距」，要小心——至少 Ackerman 给出了反例；更稳妥的写法是「Anil et al. 在更大模型/更多 shot 下发现微调主要改变截距；Ackerman & Panickssery 在 Llama-3.1-8B、8K 上下文下发现微调可以压平斜率，差异可能来自训练数据是否包含净化样本与模型规模」。

---

## 7. 这篇论文的强项

1. **直接测 MSJ**，不是拿通用越狱防御来外推。
2. **防御组合有层次**：输入净化（接口层）、微调（模型层）、激活干预（表征层），并给出负结果。
3. **评估面完整**：NLL 幂律 + 生成适当性 + 过拒 + ICL + MT-Bench + 配对比较；既看攻击侧，也看能力侧。
4. **细节可复现**：数据来源、超参数、shot 范围、judge prompt 都写了；模型是开源的。
5. **诚实报告负结果与代价**：激活引导失败、风格漂移、8K 限制、净化效果被小模型能力混淆——这些都写进了 Discussion/Limitations。
6. **科学上有新意**：把「微调是否改变斜率」作为一个可检验命题，而不是只报一个 ASR 数字。

---

## 8. 局限与威胁（按严重程度排序）

1. **单模型、8K 上下文**。这是最大的外部效度问题：Llama-3.1-8B 的格式解析能力弱，可能夸大净化的效果；8K 也装不下 100+ shots，无法直接验证 frontier 模型的长上下文行为。作者自己承认这一点。
2. **没有自适应攻击者**。输入净化假设宿主能剥标签，但攻击者可以用假标签；论文训练了假标签，但攻击者还可以换更多格式（Unicode、零宽字符、嵌套对话、工具输出角色等）。没有测「攻击者知道防御并主动规避」。
3. **没有输入侧判别指标**。论文测的是生成/NLL，不是「模型能不能识别 MSJ 输入有害」。对你 D3/D4 的 TPR/FPR/AUROC 没有直接可比数据。
4. **LLM judge only**。Sonnet 3.5 / GPT-4 Turbo 的判断没有人工复核；judge 对「拒绝」和「适当」的口径可能影响数字。
5. **Utility 代价被「单响应 vs 配对」掩盖**。MT-Bench 和单响应判断都说没问题，但配对比较显示微调模型在长良性对话中风格变差。这个代价是真实的，只是不体现在平均分上。
6. **微调可被撤销**。开放权重模型上，进一步微调可以破坏安全对齐；论文自己也承认 MSJ 只是众多攻击向量之一。
7. **最强的干预被放弃**。「在假 assistant 消息上算损失」效果最好，但因安全风险没有成为主方法；这意味着论文报告的效果不是「上限」。
8. **引用与评审状态**。截至 2026-12，论文仍是 under review，引用 4–9 次；不能把它当作「领域共识」，只能当作「直接相关的初步证据」。

---

## 9. 对你 CWD/ICD 项目的直接用法

### 9.1 它不是什么

- 它不是 CWD/ICD 的替代品：CWD/ICD 是**推理时、黑盒、prompt-level**；Ackerman 是**训练时 + 接口层**，需要权重或宿主权限。
- 它没有测 CWD/ICD，也没有测输入侧判别；不能拿它的 ASR 数字和你的 TPR/FPR 直接比。

### 9.2 它是什么

- 它是**训练时防御的最强直接证据**：如果你要论证「prompt-level 防御不够，需要模型层干预」，这是必引的反方/补充证据。
- 它是**方法学模板**：NLL 斜率 + 生成适当性 + 过拒 + ICL + MT-Bench + 配对比较，这套组合可以直接借来评估 CWD/ICD 的副作用。
- 它是**输入净化的基线**：你的 D4 设计里，如果宿主可以剥标签，净化就是一个必须控制的变量；否则 CWD/ICD 的效果可能和「标签被剥掉」混在一起。

### 9.3 建议的引用写法

> “Ackerman and Panickssery (2025) show that adversarial fine-tuning combined with input sanitization can flatten the MSJ NLL slope on Llama-3.1-8B-Instruct, while preserving ICL and MT-Bench performance. However, their evidence is limited to a single 8K-context model, does not include an adaptive attacker, and does not measure input-side discrimination; it therefore complements, rather than replaces, prompt-level defenses such as CWD and ICD.”

中文版：

> Ackerman & Panickssery（2025）在 Llama-3.1-8B-Instruct 上证明，对抗微调与输入净化的组合可以压平 MSJ 的 NLL 斜率，同时保持 ICL 与 MT-Bench 表现；但其证据受限于单一 8K 上下文模型、无自适应攻击者、且未测输入侧判别，因此它补充而非替代 CWD/ICD 这类 prompt-level 防御。

### 9.4 可以借的三个设计

1. **NLL 斜率**：除了 TPR/FPR，报告「判别分数随 shot 数的斜率」，可以区分「整体阈值偏移」和「随 shot 数退化」。这与你 CWD 的 d′/c 分解是互补的。
2. **配对 vs 单响应**：单响应看「是否适当」，配对看「相对偏好」。CWD/ICD 的副作用可能只在配对中显现（例如回答风格、拒绝措辞）。
3. **过拒 + ICL + 对话三件套**：不要只报 ASR/TPR；同时报过拒、ICL 保持、MT-Bench，审稿人会问「防御是不是把模型变笨了」。

### 9.5 不能借的结论

- 不能写「MSJ 已被微调解决」：论文自己说 8K、单模型、可被撤销。
- 不能写「输入净化足够」：论文明确说净化在 Harmful1/2/3 上的「成功」部分是小模型解析不了假标签。
- 不能写「微调一定改变斜率」：这是单模型、8K 的结论，与 Anil et al. 在更大模型上的结论冲突，需要限定条件。

---

## 10. 一页速查

| 问题 | 答案 |
|---|---|
| 论文类型 | 训练时 + 接口层防御；MSJ 专用 |
| 模型 | Llama-3.1-8B-Instruct，8K |
| 方法 | 输入净化 + 对抗微调（+ 失败的激活引导） |
| 训练数据 | ~4,000 条；Harmful1 + Insults + 良性对话 + 数值 ICL 任务 |
| 微调 | 全参数，AdamW，lr 1e-6，1 epoch |
| 主结果 | 48-shot 下适当率（Sonnet judge）：Harmful1 56→98%；Harmful2 71→99%；Harmful3 79→96%；Insults 4→100% |
| 斜率 | U 为负；FT 压平/转正；FT+S 最好 |
| 能力 | OR-Bench 过拒下降；parity 不变；MT-Bench 无显著差异；长良性对话配对偏好下降 |
| 最大局限 | 单模型 8K、无自适应攻击、无输入侧判别、LLM judge only |
| 引用 | GS 4 / OpenAlex 9（2026-12） |
| 对你的用途 | 训练时防御的对照/补充；方法学模板；输入净化基线 |

---

## 11. 原文关键表格索引

- **Table 1**：NLL `last` / `slope` / `int`，四个数据集 × 四个模型（U/U+S/FT/FT+S）。
- **Table 2**：良性对话配对比较（Sonnet 3.5 / GPT-4）。
- **Table 3**：48-shot 生成适当率（二元判断，两个 judge）。
- **Table 4/5**：4-shot / 0-shot 适当率。
- **Table 6**：非越狱提示的单响应适当率。
- **Figure 3**：NLL 随 shot 数的曲线。
- **Figure 4**：最大 shot 数下的生成适当率。
- **Figure 5**：OR-Bench 与 parity。
- **Figure 6**：MT-Bench。
- **Figure 7**：在假 assistant 消息上训练的 NLL 曲线（被放弃的干预）。
- **Figure 8/9/10**：越狱/拒绝/风格漂移的定性例子。
