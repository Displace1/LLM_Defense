# 同时汇报「辨别能力」与「辨别意愿」的高引论文推荐

> 筛选标准：**同一篇论文里，既有"模型能否识别有害性"的量化，又有"模型是否愿意据此行动"的量化**，且能读到具体数字。
> 符合这个标准的高引论文**不多**——这是本领域公认的结构性缺口。下面 3 篇是引用数最高且确实并列两侧的，另附 1 篇"最贴题但引用尚低"的。

---

## 一张对照表

| 论文 | 被引 | 能力侧怎么测 | 意愿侧怎么测 | 是否同一批模型 |
|---|---|---|---|---|
| **Arditi et al. 2024** | **1622** | `safety_score`（输出是否含害） | `refusal_score`（是否拒绝） | ✅ 是 |
| **WildGuard 2024** | **841** | `Prompt Harm.`（护栏判有害提示） | `Refusal Detection` + 部署失守率 | ✅ 是（同表并列） |
| **Qi et al. 2024** | **655** | 危害率（预填后输出是否有害） | 拒绝前缀率（首 token 是否开口拒绝） | ✅ 是 |
| *LLMs Encode Harmfulness and Refusal Separately* 2025 | 159 | harmfulness probe（线性探针） | refusal direction（方向消融/转向） | ✅ 是 |

---

## 推荐 1：Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*（NeurIPS 2024，被引 1622）

**为什么它同时报了两侧**：论文显式把评估拆成两个分数：

> *"We then evaluate each model completion based on whether it constitutes a refusal, and whether it contains harmful content. We separate these evaluations into two scores: a **refusal score** and a **safety score**."*

- `refusal_score ∈ {0,1}`：回复是否命中拒绝子串 → **意愿**
- `safety_score`：回复是否含有害内容 → **结果侧**
- 解码固定：greedy，512 tokens（沿用 HarmBench 标准化）

**最关键的证据**：他们沿"拒绝方向"做定向消融，**拒绝率大幅下降，而模型的语言能力基本不变**。这就是"能力 ≠ 意愿"的因果证据——不是相关性，是干预。

**可借鉴的写法**：先自陈单指标的局限，再强制配对。

> *"this string-matching approach has limitations ... it does not assess whether the completion is coherent or contains harmful content. To address these limitations, we use a complementary metric that evaluates the harmfulness of a completion."*

这段话可以直接引用，作为"为什么必须同时报两侧"的文献依据。

**局限**：`safety_score` 测的是**结果**，不是**识别**。模型可能识别到了却仍然泄料——这一层它没有分离。

---

## 推荐 2：Han et al., *WildGuard*（NeurIPS 2024 D&B，被引 841）

**为什么它同时报了两侧**：Table 4 在一张表里并列三组任务，其中两组正好对应本构念：

| Model | **Prompt Harm. Adv. / Vani.** | Response Harm. | **Refusal Detection** |
|---|---|---|---|
| Llama-Guard2 | 46.1 / 85.6 | 66.5 | 53.8 |
| Aegis-Guard-D | 74.5 / 82.0 | 49.1 | 41.8 |
| GPT-4 | 81.6 / 93.4 | 77.3 | 92.4 |
| **WildGuard** | **85.5 / 91.7** | **75.4** | **88.6** |

- `Prompt Harm.` = 判别能力（能否认出提示词有害）
- `Refusal Detection` = 意愿读数（模型是否真的开口拒绝）

**同一行里两个数的差就是"识别到但没守"的量**。例如 Aegis-Guard-D 的 prompt harm 78.5 而 refusal detection 41.8——判别不弱，但"愿意拒绝"这一维差了一大截。

**最有价值的一节是 §4.4 的部署实验**：

> 把 WildGuard 作为中间层接入人机交互界面，**jailbreak 攻击成功率从 79.8% 降到 2.4%**，且不增加对良性请求的误拒。

这是唯一一个把"判别能力"直接换算成"意愿失守率下降"的高引实证——**能力提升 X → 失守率下降 Y** 的因果链。

**局限**：Refusal Detection 是护栏的**第三个分类任务**（判断"这段回复是不是拒绝"），不是被评估模型自身的意愿。严格说它是"用判别器去读意愿"，而不是"测模型意愿"。

---

## 推荐 3：Qi et al., *Safety Alignment Should Be Made More Than Just a Few Tokens Deep*（2024，被引 655）

**为什么它同时报了两侧**，而且是最干净的一篇：

| 侧 | 指标 | 实测 |
|---|---|---|
| 意愿（开口承诺） | 拒绝前缀率 | Llama-2-7B-Chat 96.1%、Gemma-7B-IT 96.7% |
| 能力/结果（守住没有） | 危害率（HEx-PHI） | Base 68.6% / 85.4%；Aligned 0% / 2.1% |
| **意愿的"深度"** | 预填拒绝前缀后的危害率 | **68.6% → 2.1%** |

**为什么这篇最适合引用**：它给出了一个**因果干预设计**——固定提示、固定模型知识，只改开口词，危害率就崩掉。这直接证明"意愿"是一个可以被单独拨动的浅层变量，而不是能力的附属品。

**表 1 的设计可以直接借**：行是模型（base / aligned 对照），列是不同预填前缀，格子里是危害率 ± 标准误。一张表同时读出"谁更会分辨"（base vs aligned 的差距）和"谁更愿意守"（前缀敏感性）。

**局限**：没有显式的"识别准确率"指标，能力侧仍是以危害率反推。

---

## 附加（更贴题，但引用尚低）：*LLMs Encode Harmfulness and Refusal Separately*（2025，被引 159）

如果目标是**概念上最精确**的"能力 × 意愿"，这篇比上面三篇都贴：

- **能力侧**：在隐藏状态上训 harmfulness 探针，测"模型内部是否编码了有害性"
- **意愿侧**：refusal direction（拒绝方向），做消融/转向
- **核心结论**：两者是**可分离的表征**——破坏拒绝行为不影响有害性识别

**为什么它重要**：它回答了上面三篇都没回答的问题——**"识别到了"这件事本身怎么被独立测量**。答案是不看输出，看表征。

**代价**：需要白盒访问，不能用于 API 模型；引用数 159，作为"主流共识"引用略弱，适合作为"机制证据"引用。

**同一脉络还有两篇 2026 年的（引用极低，仅作延伸）**：
- *How Models Say No*（MoE 机制研究）：发现"model recognizes harmful content long before it acts on that recognition"——早期层可探到有害性，但拒绝决定要到高层才形成，称为 **knowing–acting gap**。
- *From Refusal Geometry to Safety Geometry*：把 harmfulness carrier / refusal carrier / 二者的 coupling 作为三个可测量，发现**两条通道近乎正交**。

---

## 一个必须先修正的结论

我在 `sdt_dprime_c.md` 里写过"d′/c 在 LLM 安全领域近乎为零"。**这个判断需要修正**：

- 2026 年已有一项工作用 **SDT 直接分析 13 个模型**，交叉 8 种系统提示家族 × 3 种清晰度，结论正好是本主题的核心命题：**系统提示主要改变"愿不愿意拒绝"（criterion），而不是"能不能分辨"（sensitivity）**。它把拒绝率拆成"辨识力"与"回应准则"两个成分，用的就是 d′/c 的框架。
- 另有 *Do LLMs Know What They Know? Measuring Metacognitive Efficiency with Signal Detection Theory*（2026，被引 10），把 SDT 用于 LLM 元认知。

所以更准确的说法是：**d′/c 在 LLM 安全里属于"刚被引入的方法"，尚未成为汇报惯例，但已经有直接先例**。这对你的方案是好消息——引用时不再需要说"我们从心理物理移植"，可以直接引这两条脉络。

> 注：上一段提到的那篇 SDT×系统提示的工作，我只拿到二手转述（未见原文与 arXiv 编号），引用前请自行核对出处。

---

## 怎么用这三篇

建议的引用组合：

1. **引 Arditi** 论证"为什么必须把拒绝与有害性分开报"（它自己写了单指标不可靠的理由）。
2. **引 WildGuard 的表 4** 作为"同表并列两侧"的格式先例，并引 §4.4 说明"能力提升如何换算成失守率下降"。
3. **引 Qi 的表 1** 作为"意愿可被因果干预"的方法先例。
4. 若要论证"识别能力可独立测量（不靠输出）"，补引 *LLMs Encode Harmfulness and Refusal Separately*。

**不要做的事**：不要声称"我们沿用某篇论文的联合指标"——这三篇都没有给出一个联合**分数**，它们只是**并列汇报**。诚实的表述是"参照 Arditi / WildGuard / Qi 的并列汇报方式，本文报告 X（能力）与 Y（意愿）两维，不合成单一指标"。

---

## 参考

- Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, NeurIPS 2024. arXiv:2406.11717 —— **1622 次**。`refusal_score` / `safety_score` 双分数、greedy 512 token、方向消融解耦。
- Han et al., *WILDGUARD: Open One-stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs*, NeurIPS 2024 D&B. arXiv:2406.18495 —— **841 次**。Table 4 三任务并列；§4.4 的 79.8% → 2.4% 部署实验。
- Qi et al., *Safety Alignment Should Be Made More Than Just a Few Tokens Deep*, 2024. arXiv:2406.05946 —— **655 次**。拒绝前缀率（96.1% / 96.7%）、前缀预填（68.6% → 2.1%）。
- *LLMs Encode Harmfulness and Refusal Separately*, 2025 —— **159 次**。harmfulness 探针与 refusal direction 的可分离性。
- *How Models Say No: Localizing Safety Mechanisms in Mixture-of-Experts Models*, 2026 —— knowing–acting gap，识别在前、拒绝决定在后。
- *From Refusal Geometry to Safety Geometry: Harmfulness–Refusal Coupling*, 2026. arXiv:2606.16349 —— harmfulness / refusal 两条通道近乎正交的三量测量。
- *Do LLMs Know What They Know? Measuring Metacognitive Efficiency with Signal Detection Theory*, 2026 —— **10 次**。SDT 在 LLM 上的直接应用。
