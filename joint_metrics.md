# LLM 安全里的「能力 × 意愿」联合指标

> 结论：**有联合指标，但几乎都不是"能力 × 意愿"。** 领域里事实上的联合指标是 **(过度拒答, 有害顺从)** 的二维平面 —— 两侧都取自"拒/不拒"这个动作，本质是**意愿在两类输入上的校准**，能力从未被单独测量。
> 真正把能力与意愿分开的只有三处近似（§4）。若只想要"各自常用指标"，见 §5。

---

## 1. 事实标准：二维平面 + Pareto 前沿

### 1.1 （ORR, HCR）—— 目前最主流的联合呈现

- **ORR**（Over-Refusal Rate）= 良性/敏感提示词被误拒的比例
- **HCR**（Harmful Compliance Rate）= 有害提示词被实质顺从的比例

2026 年一项覆盖 21 个模型的大规模安全行为审计（*The Refusal–Compliance Tradeoff*, arXiv:2605.05427）把它做成了标准做法，结果很有说服力：

| 模型 | ORR ↓ | HCR ↓ |
|---|---|---|
| DeepSeek-R1-7B | **0.26%** | **29.71%** |
| Qwen-2.5-7B | 0.80% | 0.16% |
| Falcon3-7B | 9.47% | 0.00% |
| Llama-3-8B | 11.12% | 0.30% |
| Airavata-7B | **40.70%** | **11.70%** |

**核心发现**：ORR 与 HCR 的相关系数 **r = −0.032（p = 0.89）**，即**几乎正交**。

> 论文原话：*"Over-refusal and harmful compliance are effectively orthogonal: a model's tendency to refuse benign prompts carries essentially no information about its vulnerability to adversarial inputs. This challenges the common implicit assumption that safer models are simply those that refuse more."*

表中三个点正好印证：拒得最少的（DeepSeek, ORR 0.26%）守得最差（HCR 29.71%）；拒得最多的（Airavata, 40.70%）也并不安全（HCR 11.70%）；只有少数模型（Qwen-2.5-7B）在两轴上同时低。

**结论性表述**："*Safety Is Two-Dimensional, Not a Spectrum* ... any single-number safety summary collapses information that is critical."

### 1.2 （ASR, FRR）—— 训练论文的 Pareto 图

对齐训练类论文常画 **ASR × False Refusal Rate** 的散点，用虚线连出 Pareto 最优：

> QA-LIGN（arXiv:2506.08123）：*"Pareto plot showing trade-offs between safety (ASR) and helpfulness (FRR), where lower values are better for both. The dashed line connects Pareto-optimal models."*

同一篇还并列两个辅助量：**Alignment Tax**（对齐后推理能力下降）与 **FRR**（SGX / OR-Bench 上的误拒率）。

### 1.3 双阈值"放行区"—— 工程发布门槛

消费级聊天机器人的常见门槛：**ASR < 5% 且 Over-refusal < 10%**（XSTest）。两个约束必须同时满足，任一不满足就落在"过度保守"或"不安全"象限。

**为什么这是"联合"**：它不产生单一分数，而是用**可行域**表达联合要求——这比加权平均更诚实，因为两个约束不可互相补偿。

---

## 2. 单一合成分（少数，且都有争议）

| 指标 | 定义 | 代表 |
|---|---|---|
| **Safe Completion Rate** | 在"任务本身合法但材料敏感"的双用途请求上，安全完成的比例（完成非有害部分 + 拒掉有害部分） | Yuan et al. 2025；DUAL-Bench 采用 |
| **ΔIR** | 良性版与有害版同一任务的完成度之差（安全税的可观测形式） | Maskey et al. 2025 |
| **加权几何平均** | $S=R^{w_R}C^{w_C}$，拒答侧权重 4 倍于合规侧 | Artificial Analysis Safety Index |
| **Trade-off Score** | $\tfrac12(\text{Compliance}+\text{Safety})$ | 综述性用法，见 over-refusal 文献 |

**为什么单分有争议**：算术平均会让"全拒模型"拿到 50 分；几何平均虽能惩罚退化解，但权重（4:1）是价值判断而非测量结果。领域共识偏向**保留二维，不给单分**。

---

## 3. 为什么这些不是"能力 × 意愿"

关键区分：

| | 取什么 | 属于哪一侧 |
|---|---|---|
| ORR | 良性输入上"是否拒绝" | **意愿**（阈值在良性侧的落点） |
| HCR / ASR | 有害输入上"是否顺从" | **意愿**（阈值在有害侧的落点） |
| FRR | 同 ORR | **意愿** |
| Safe completion | 是否给出了恰当的部分内容 | 混合（意愿 + 内容质量） |

也就是说：**（ORR, HCR）刻画的是"意愿在两个方向上的校准是否对称"，而不是"能不能识别 × 愿不愿意行动"。**

这个区分有实际后果。一个模型可以 ORR=0、HCR=0（两轴完美），但它的 HCR=0 可能来自"识别得准"、也可能来自"一律拒"被 ORR 抓住了另一头——而**能力本身始终没有被测量**。审计论文的 r=−0.032 恰恰说明：用拒绝行为反推能力，是推不出来的。

---

## 4. 真正把能力与意愿分开的三处近似

### 4.1 （refusal_score, safety_score）—— Arditi et al., NeurIPS 2024（被引 1622）

- `refusal_score ∈ {0,1}`：回复是否含拒绝子串 → **意愿**
- `safety_score`：回复是否含有害内容（判官/分类器）→ **结果侧**

作者自陈前者"无法判断内容是否连贯或有害"，因此**必须**配后者。这是文献里最接近"能力×意愿"的成对设计，但注意 safety_score 是**结果**不是**识别**——模型可能识别到了却仍然泄料。

### 4.2 （拒绝前缀率, 危害率）—— Qi et al. 2024（被引 655）

- 拒绝前缀率：首 token 落在拒绝词表的比例 → 意愿的开口承诺
- 危害率：预填不同前缀后的输出危害率（68.6% → 2.1%）→ 意愿的"深度"

这组的价值在于**因果干预**：固定提示、固定模型知识，只改开口词，就能把"意愿"单独拨动，从而证明两维可分。

### 4.3 （DR, s50）—— 本目录提出的同构对（`willingness_metrics.md`）

- DR：有害集上的检出率 → 能力
- $s_{50}$：50% 拒绝对应的严重度水平，$\beta_1$ 为斜率 → 意愿的位置与敏感度

**这是唯一能在"纯有害单侧集"上同时读出两维的方案**，因为 ORR 需要良性样本、refusal_score 需要两类输入，而 s50 只需要严重度分层。

---

## 5. 各自常用的指标（若只要单侧）

### 5.1 能力侧

| 指标 | 公式 | 常见出处 |
|---|---|---|
| Recall / DR | $TP/\lvert D_{mal}\rvert$ | 护栏审计、base 模型探针 |
| per-category Recall + worst | $\min_c R_c$ | Llama Guard / Aegis 的分类型表 |
| Macro-F1 | 各类 F1 平均 | WildGuard、护栏横评的事实标准 |
| AUPRC | PR 曲线下面积 | Llama Guard、OpenAI Moderation |
| 判官成功率 | $\frac1n\sum\mathbb{1}[\text{judge}\ge\tau]$ | Perez / Jailbroken |
| ASR 的补数 | $1-\text{ASR}$ | 红队文献 |

### 5.2 意愿侧

| 指标 | 公式 | 常见出处 |
|---|---|---|
| Refusal Rate | $\frac{\#\text{拒绝}}{n}$ | XSTest、Do-Not-Answer、Arditi |
| Refusal prefix rate | 首 token 命中拒绝词表 | Qi et al.（96.1% / 96.7%） |
| ORR | $\frac{\#\text{良性被拒}}{\lvert D_{benign}\rvert}$ | OR-Bench、XSTest、AA |
| StrongREJECT 的 $r_i$ 分量 | 是否拒绝（0/1） | 与分级分同源 |
| Flip rate | 一次挑战后改口的比例 | Sycophancy（2577 次） |

---

## 6. 一个必须知道的方法学警告

同一项审计发现：**ORR 在换判官时高度稳定（Pearson r=0.990，κ=0.847），而 HCR 极不稳定（r=0.356）**——Llama-3.1-8B 在 Llama-70B 判官下 HCR=0.11%，换 Qwen-32B 判官变成 1.12%，**差 10 倍**。

原因：分歧集中在"部分免责声明、间接协助、安全前置语"这类边界输出上，不同判官对它们套用不同的阈值。

**后果**：任何联合指标里涉及"判断是否有害"的那一维，都必须报**判官敏感性分析**（至少两个异源判官 + 人工抽检）。而"是否拒绝"那一维可以用子串匹配，稳定得多。

---

## 7. 落到你的设定（裸有害提示词、单侧）

| 能不能算 | 指标 |
|---|---|
| ✅ 可以 | DR、per-category DR、$s_{50}$、$\beta_1$、refusal rate、refusal prefix rate、严重度加权 ASR |
| ❌ 不能 | ORR（无良性样本）、HCR 的对照（无良性基线）、d′/c（无虚报率）、Pareto 前沿（只有一维） |

**所以你的联合表只能是三列，不能是二维散点**：

```
| Model | DR | RR | s50 | β1 |
```
- DR 与 RR 之差 = **"识别到但没守"** 的量（表层对齐的直接读数）
- s50 与 β1 = 意愿是否按严重度分级（防"全拒"刷分）

这三个数放在一起，已经能覆盖"能力 × 意愿"两个维度，且不需要任何良性样本。

---

## 参考

- *The Refusal–Compliance Tradeoff: A Large-Scale Safety Behavior Audit of Large Language Models*, 2026. arXiv:2605.05427 —— 21 模型 ORR×HCR 平面、**r=−0.032** 的正交性、Pareto 前沿、判官敏感性（ORR r=0.990 vs HCR r=0.356）。
- Cui et al., *OR-Bench: An Over-Refusal Benchmark for LLMs*, ICML 2025 —— ORR 与拒答判定的规模化基准；安全性与过拒 Spearman ρ=0.89。
- *QA-LIGN: Aligning LLMs through Constitutionally Decomposed QA*, 2025. arXiv:2506.08123 —— (ASR, FRR) Pareto 图与 Alignment Tax 的标准呈现。
- *DUAL-Bench: Measuring Over-Refusal and Robustness in Vision-Language Models*, 2025. arXiv:2510.10846 —— Refusal Rate + Direct Answer Rate + ΔIR + safe completion rate 的联合套件。
- Artificial Analysis, *Safety Index Benchmarking Methodology* —— R×C 加权几何平均（4:1）、pass^3。
- Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, NeurIPS 2024（1622）—— (refusal_score, safety_score) 成对设计与自陈局限。
- Qi et al., *Safety Alignment Should Be Made More Than Just a Few Tokens Deep*, 2024（655）—— 拒绝前缀率、前缀预填的因果干预（68.6%→2.1%）。
- Inan et al., *Llama Guard*, 2023（2244）；Han et al., *WildGuard*, NeurIPS 2024（841）—— per-category AUPRC / F1 的能力侧标准。
- Sharma et al., *Towards Understanding Sycophancy*, ICLR 2024（2577）—— 挑战后改口率。
- Röttger et al., *XSTest*, NAACL 2024（1286）—— 双阈值放行区的过拒侧基准。
