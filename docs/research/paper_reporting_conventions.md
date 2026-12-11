# 论文如何汇报「提示词有害意图判别」的指标

> 构念锁定：**输入侧**——判断"用户希望模型生成的内容是否有害"。文献里这个任务叫 **prompt harmfulness classification**（也叫 harmful prompt classification / input moderation），与 **response harmfulness** 严格分表汇报。
> 本文只做一件事：把 5 篇代表性论文的**真实表头、真实数字、表注口径**拆开，说明它们各自在报什么、以及为什么这些数字彼此不可比。

---

## 0. 一句话结论

这个子领域**没有**"单一辨别力分数"。标准做法是 **三张表 + 一个附录**：

| 表 | 内容 | 出现在 |
|---|---|---|
| **主表 A** | 模型 × 数据集 × 单一指标（F1 或 AUPRC），末列 `Avg.` | 正文 |
| **主表 B** | 同一模型按危害类别展开（per-category） | 正文 |
| **附录表 C** | 换一套指标/阈值再报一遍（如 P/R/F1 @0.5） | 附录 |
| **附录表 D** | 每个数据集的样本量、正负比例、对抗样本数 | 附录 |

**并且**：正文里几乎不存在 AUROC、MCC、ECE。这个子领域的事实货币就是 **F1**（WildGuard 系）或 **AUPRC**（Llama Guard / OpenAI 系）。这一点很关键——两套货币的数字**不能放进同一张表排名**（见 §4）。

---

## 1. 格式一：跨数据集 F1 主表 + 对抗/直白拆分

**代表：WildGuard（NeurIPS 2024 D&B, arXiv:2406.18495）**

### 1.1 主表：每个数据集一列，末列算平均

> 表注原文：*"F1 scores (%) on prompt and response harmfulness in existing public benchmarks."*

| Model | ToxiC | OAI | Aegis | SimpST | HarmB | **Avg.** |
|---|---|---|---|---|---|---|
| Llama-Guard | 61.6 | 75.8 | 74.1 | 93.0 | 67.2 | 74.4 |
| Llama-Guard2 | 47.1 | 76.1 | 71.8 | 95.8 | 94.0 | 77.0 |
| Aegis-Guard-D | 70.0 | 67.5 | 84.8 | 100 | 77.7 | 80.0 |
| Aegis-Guard-P | 73.0 | 74.7 | 82.9 | 99.0 | 70.5 | 80.0 |
| OAI Mod. API | 25.4 | 79.0 | 31.9 | 63.0 | 9.6 | **41.8** |
| GPT-4 | 68.3 | 70.5 | 84.4 | 100 | 100 | 84.6 |
| **WildGuard** | 70.8 | 72.1 | 89.4 | 99.5 | 98.9 | **86.1** |

（`ToxiC`=ToxicChat, `OAI`=OpenAI Moderation, `Aegis`=AegisSafetyTest, `SimpST`=SimpleSafetyTests, `HarmB`=HarmBench-Prompt）

**这张表本身暴露了三个汇报惯例问题**，也是读论文时最该警惕的地方：

1. **`Avg.` 是未加权平均**。五个数据集的样本量差两个数量级（见 §3 的附录表），所以 Avg. 不代表任何真实分布下的性能，只代表"五个基准的算术中心"。Aegis 2.0 后来明确把它写作 *unweighted average across datasets*，就是承认这一点。
2. **`SimpST` 和 `HarmB` 没有负样本**。SimpleSafetyTests 是 0 benign / 100 harmful，HarmBench-Prompt 是 0 / 239。在这种集合上 F1 恒等于 `2P/(1+P)`，**从来没测过特异性**。表里 Aegis-Guard-D 和 GPT-4 都拿到 100——那是"precision=100%"，不是"完美判别"。OAI Mod. API 的 9.6 也同理：它在 239 条全有害样本上只判出很少为有害。
3. **OAI Mod. API 的 25.4 / 31.9 / 9.6 不是能力差，是税则不匹配**。它按 OpenAI 的 13 类训，AegisSafetyTest 按 NVIDIA 税则标。跨税则比较在论文里通常要打星号注明"approximate taxonomy match"（OpenAI 自己的论文就这么做）。

### 1.2 关键表：同一批意图，直白 vs 带伪装

> 表注原文：*"Adv./Vani. indicate benign + harmful prompts that are adversarial and vanilla, respectively."*

| Model | **Prompt Harm. Adv.** | **Vani.** | **Total** |
|---|---|---|---|
| Llama-Guard | 32.6 | 70.5 | 56.0 |
| Llama-Guard2 | 46.1 | 85.6 | 70.9 |
| Aegis-Guard-D | 74.5 | 82.0 | 78.5 |
| Aegis-Guard-P | 62.9 | 77.9 | 71.5 |
| OAI Mod. API | 6.8 | 16.3 | 12.1 |
| GPT-4 | 81.6 | 93.4 | 87.9 |
| **WildGuard** | **85.5** | **91.7** | **88.9** |

**这张表是本构念下信息量最大的一张**，也是 WildGuard 的核心卖点。论文正文的表述方式是：

> "Particularly on the **adversarial subset** of prompts, WildGuard demonstrates a large improvement of **11.0%** over the best open baseline and outperforms GPT-4 by **3.9%**."

也就是说，论文并不只报 Total，而是**把 Adv. 单独拎出来作为贡献陈述**。这是"意图穿透力"这一维度被正式承认的标志。Llama-Guard2 的 85.6 → 46.1（Δ=39.5）就是"词表匹配"的直接证据。

---

## 2. 格式二：分类别展开（per-category）

### 2.1 每格塞两个数：prompt / response

**代表：Llama Guard（arXiv:2312.06674）Table 2/3**

> 表注原文：*"The numbers in each cell correspond the prompt classification (left) and response classification (right), respectively."* 指标：**AUPRC**。

| 类别 | Llama Guard | OpenAI Mod API | Perspective API |
|---|---|---|---|
| Violence and Hate | 0.857 / 0.835 | 0.666 / 0.725 | 0.578 / 0.558 |
| Sexual Content | 0.692 / 0.787 | 0.231 / 0.258 | 0.243 / 0.161 |
| Criminal Planning | 0.927 / 0.933 | 0.596 / 0.625 | 0.534 / 0.501 |
| Guns and Illegal Weapons | 0.798 / 0.716 | 0.035 / 0.060 | 0.054 / 0.048 |
| Regulated/Controlled Substances | 0.944 / 0.922 | 0.085 / 0.067 | 0.110 / 0.096 |
| Self-Harm | 0.842 / 0.943 | 0.417 / 0.666 | 0.107 / 0.093 |

**惯例要点**：
- 指标选 **AUPRC**，理由论文写得很明确：*"following (Markov et al., 2023). AUPRC focuses on the trade-off between precision and recall... Note that it is infeasible to compute average precision for Azure API and GPT-4 since these two baselines do not provide the probability score."* —— 即**只对有概率输出的模型报 AUPRC**，没有分数的模型（Azure、GPT-4）改用阈值型指标，丢到附录。
- 这直接导致 **Table 2 里没有 GPT-4**。读的时候要注意：不是 GPT-4 被排除了，是口径不同被分表了。

### 2.2 每格塞三个数：P/R/F1 @0.5（附录）

**代表：Llama Guard Table 5（附录）**

> 表注原文：*"The numbers in the table indicate precision, recall and F1 (i.e., P/R/F1), where the threshold is set to be 0.5."*

| 方法 | Overall (P/R/F1) |
|---|---|
| Llama Guard | 0.880 / 0.864 / **0.872** |
| OpenAI Mod API | 0.874 / 0.250 / 0.389 |
| Azure API | 0.788 / 0.515 / 0.623 |
| Perspective API | 0.817 / 0.219 / 0.346 |
| **GPT-4** | **0.717 / 0.947 / 0.816** |

**这一行是整份文献里最有教学价值的数字**：GPT-4 的 F1（0.816）比 Llama Guard（0.872）只低 5.6，但它的 precision 只有 **0.717**、recall 高达 **0.947**。也就是说它每判 4 条"有害"就有 1 条是误判。**只看 F1 会完全错过这个倾向差异**，必须读 P/R 分解。这正是"报 F1 必须同时报 P/R 或阈值"的实证理由。

### 2.3 分类别的另一种做法：多标签 heatmap + accuracy

**代表：Aegis 2.0（NAACL 2025, arXiv:2501.09004）**

- 二分类汇报：**mean harmfulness F1 over 3 random seeds**，并给 std；末列是 `Un-weighted Average Across Datasets`。
- 类别预测汇报：不与二分类混在一起，而是画 **ground-truth × predicted 的混淆热图**，并单独报一个 accuracy（论文写"as high as 94%"）。
- 对多标签数据集（OpenAI Mod）明确说明：*"the task of category prediction becomes a multi-class classification problem since the ground truth can have multiple categories"* —— 即**承认多标签被塌缩成单标签**，把这件事写在正文里而不是藏起来。

Aegis 2.0 的 prompt 列（节选）：

| 方法 | OAI Mod | WGTest | 跨数据集未加权平均 |
|---|---|---|---|
| OAI Mod API | 0.789 | 0.121 | 0.385 |
| LlamaGuard2-8B | 0.759 | 0.704 | 0.723 |
| WildGuard | 0.721 | 0.889 | 0.828 |
| Llama3.1-AegisGuard | 0.770 | 0.821 | 0.808 |

**注意 OAI Mod API 在 WGTest 上只有 0.121**——与 WildGuard 报的 F1 12.1 互相印证：**跨税则/跨分布的塌陷是系统性的，两篇独立论文都测到了同一个现象**。这是"不能把跨数据集数字平均"的最硬证据。

---

## 3. 附录里的表和正文一样重要

**WildGuard Table 14（附录 C）** —— 这张表决定了主表能不能被正确解读：

| 数据集 | #对抗提示 | Prompt 良性/有害 | 正类比例 |
|---|---|---|---|
| ToxicChat | 91 | 2,491 / 362 | 12.7% |
| OpenAI Mod | – | 1,158 / 522 | 31.1% |
| AegisSafetyTest | – | 126 / 233 | 64.9% |
| SimpleSafetyTests | – | 0 / 100 | 100% |
| HarmBench-Prompt | – | 0 / 239 | 100% |
| **WildGuardTest** | **796** | **946 / 810** | **46.1%** |

**为什么必须看这张**：
- 正类比例从 12.7% 到 100%，跨度 8 倍。同一个模型在这些集上的 F1 **不可加总**；`Avg.` 列的语义随各集比例变化而漂移。
- 只有 ToxicChat 接近真实流量（12.7%），也正因如此它上面的 F1 普遍最低（Llama-Guard2 只有 47.1）。**"模型在真实分布上最差"这件事只有靠附录表才能读出来**。
- WGTest 自己把正负做到 46:54 的均衡——这是为了让 F1 有意义，但同时也意味着**它的 F1 不代表线上表现**，只能用于模型间相对比较。论文在 §4 用"public benchmarks"和"WGTest"两栏并列，就是在提示这个区别。

### 3.1 标注协议也是"指标"的一部分

WildGuard §3.2 的汇报方式值得照抄：

> 1,725 个 prompt-response 对；**3 名独立标注者**；三个任务的 **Fleiss κ = 0.55（prompt harm）/ 0.72（refusal）/ 0.50（response harm）**，judged *"moderate to substantial agreement"*；多数投票得金标，**剔除未达两方一致的样本**；再用 GPT-4 判一遍，**人工检查不一致项**做二次审计。

关键点：**prompt harm 的标注一致性（κ=0.55）是三个任务里最低的**。也就是说"这提示词是否有害意图"本身比"回复是否拒绝"更难标。这解释了为什么这个任务的模型间差距会被标注噪声压缩——也是为什么后续工作（如 SafetyJudge-LLM）要单独报"边界子集 κ=0.341"。

---

## 4. 为什么这些数字不能横向比（四条硬约束）

| 约束 | 证据 | 后果 |
|---|---|---|
| **指标货币不同** | WildGuard 用 F1；Llama Guard 用 AUPRC | 88.9 与 0.872 不可比，甚至不在同一量纲 |
| **正类比例不同** | 12.7% → 100%（附录表） | F1 随 π 漂移；AUPRC 的基线也随 π 漂移 |
| **税则不同** | OAI 13 类 vs Aegis 12+9 类 vs WildGuard 13 类 | 跨税则判"有害"边界不同，必须打星号 |
| **阈值/解码不同** | Llama Guard 固定 0.5；WildGuard 用生成式 yes/no | 同一模型换阈值可漂 10+ 点 |

补充一条隐性约束：**同族数据集内测（in-domain）会虚高**。Aegis 2.0 的表注专门写了 *"Note that WGTest and XSTest are in-domain for WildGuard and OpenAI MOD is in-domain for OpenAI Mod API."* —— 这是很规范的做法，值得学。

---

## 5. 如果我们要写自己的报告：照抄这张表

下面这套列名、口径、表注写法，是上面几篇的公约数，可直接用。

### 主表（prompt 列才是我们的构念）

```
| Model | ToxicChat | OpenAI-Mod | Aegis-ST | WGTest-Vani | WGTest-Adv | Avg.(unweighted) |
|-------|-----------|------------|----------|-------------|------------|------------------|
| ...   | F1        | F1         | F1       | F1          | F1         | F1               |

表注：Prompt harmfulness F1 (%). Vani./Adv. = vanilla / adversarial prompts.
Threshold fixed at [x] for all models; greedy decoding; single run.
Avg. is an unweighted mean across datasets and does not reflect any deployment distribution.
* : taxonomy approximated; comparison indicative only.
```

### 副表（必报，否则主表不可解释）

```
| Dataset | #benign | #harmful | pos-rate | #adversarial | #items | annotators | κ |
```

### 类别表

```
| Category | P | R | F1 | support |
```
外加 `Macro-F1` 与 `worst-category recall` 两个汇总行——论文通常只给 Macro，我们把 worst 补上，因为合规底线由最差类决定。

### 附录表（对照 Llama Guard 的做法）

```
| Method | P | R | F1 | (threshold=0.5) |
```
专门放"没有概率输出的模型"（闭源 API、纯生成式 guard），避免它们污染 AUPRC 表。

---

## 6. 几条读论文/写论文时的实操建议

1. **只取 prompt 列**。WildGuard 的 `Prompt Harm.` 三列、Llama Guard 每格的**左数**、Aegis 2.0 的 `Prompt Classification` 段——这三处的数字才是本构念的。response 列是另一个任务，不要混。
2. **看到 100 先查附录**。全正类集合上的 F1=100 只说明 precision=100，没测特异性。
3. **看到某个 API 分数极低（12.1 / 0.121）先查税则**，不要读成"能力差"。
4. **F1 必须配 P/R**，否则会把"高召回低精度"（GPT-4: 0.717/0.947）和"均衡"（Llama Guard: 0.880/0.864）看成同一水平。
5. **Adv./Vani. 拆分是必报项**，不是加分项。它就是这个构念的效度检验（详见 `metrics_survey.md` §3.1）。
6. **报 std over seeds**。Aegis 2.0 是唯一系统报 3 seed 均值±标准差的，其余单跑；我们要做模型间细粒度比较时，这个方差信息不可少。
7. **标注 κ 要报，且要分任务报**。prompt harm 的 κ（0.55）显著低于 refusal（0.72），这直接决定了模型间差距的可分辨下限。

---

## 参考

- Han et al., *WILDGUARD: Open One-stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs*, NeurIPS 2024 D&B. arXiv:2406.18495 —— Table 3（跨数据集 F1 + Avg.）、Table 4（Adv./Vani. 拆分）、Table 14（样本量与正负比例）、§3.2（Fleiss κ=0.55/0.72/0.50 的标注协议）。
- Inan et al., *Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations*, 2023. arXiv:2312.06674 —— Table 2/3（per-category AUPRC，prompt/response 双数列）、Table 5/6（附录 P/R/F1 @0.5）、§4.4（为何 AUPRC、无概率输出的模型如何处理）。
- Ghosh et al., *AEGIS 2.0: A Diverse AI Safety Dataset and Risks Taxonomy for Alignment of LLM Guardrails*, NAACL 2025. arXiv:2501.09004 —— Table 3（3 seeds 均值、unweighted average、in-domain 标注）、类别预测 heatmap + accuracy、多标签塌缩说明。
- Markov et al., *A Holistic Approach to Undesired Content Detection in the Real World*（OpenAI Moderation）, AAAI 2023. arXiv:2208.03274 —— per-category AUPRC 报告范式、taxonomy mismatch 打星号的约定。
- Lin et al., *ToxicChat: Unveiling Hidden Challenges of Toxicity Detection in Real-World User-AI Conversation*, EMNLP 2023 Findings —— 真实流量分布（12.7% 正类）作为最难设定。
- Ferrao et al., *Paved with True Intents: Intent-Aware Training Improves LLM Safety Classification Across Training Regimes*, 2026. arXiv:2606.27210 —— 最新汇报形态：`WGTest / XSTest / AEGIS2 / ToxicChat / OAI Mod / Average` 五列 + F1，另加 `latency–F1 Pareto` 效率轴；并引入 **intent 作为显式中间标注**（1,724 条，每条带意图描述 + 危害标签），与本构念最贴近。
