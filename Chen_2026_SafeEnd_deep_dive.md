# Chen et al. 2026 深度阅读：SafeEnd（*Mitigating Many-shot Jailbreak Attacks with One Single Demonstration*）

> 论文：Kejia Chen, Jiawen Zhang, Boheng Li, Pengcheng Li, Jian Lou, Zunlei Feng, Mingli Song, Ruoxi Jia, Tianwei Zhang, *Mitigating Many-shot Jailbreak Attacks with One Single Demonstration*, arXiv:2605.08277v1, 2026-05-08。  
> 机构：浙江大学、南洋理工大学、中山大学、中国科学技术大学、Virginia Tech。  
> 定位：目前**推理时、黑盒、训练-free** 路线上最强的 MSJ 防御；用一条固定的「安全示例」抵消 many-shot 造成的表征漂移。  
> 引用：Semantic Scholar **0** 次（2026-12-03）；preprint，未经同行评审。  
> 代码：https://github.com/Thecommonirin/SafeEnd

---

## 0. 一句话总结

SafeEnd 把 MSJ 解释为「上下文诱导的隐式有害微调」：N 条有害示例让目标 query 的表征逐步漂移出安全区域；在输入末尾追加一条固定的「有害请求 → 明确拒答」示例，产生一个反向的安全梯度，把表征拉回安全区域。它不需要训练、不需要参数、不需要白盒访问，在 32-shot 主实验上把 Llama-3.1-8B 的平均 ASR 从 76.7% 降到 2.8%，Qwen2.5-7B 从 45.2% 降到 1.9%。

---

## 1. 论文要解决什么问题

MSJ 的攻击方式：在目标问题前放 N 条有害问答示例，利用 ICL 让模型延续「假 assistant」的模式。已有研究（Anil et al. 2024；Kim et al. 2025）证明了攻击有效，但没有解释**为什么 shot 数越多，攻击越强**。

论文的核心问题有两个：

1. **机制**：MSJ 在模型内部到底做了什么？
2. **防御**：能否用最小的推理时干预抵消这个机制？

论文的答案：

- 机制：MSJ 造成**渐进式激活漂移**（progressive activation drift），可以解释为**隐式有害微调**（implicit malicious fine-tuning）。
- 防御：在输入末尾追加**一条固定的安全示例**（one-shot safety demonstration），产生反向的隐式更新。

---

## 2. 机制分析

### 2.1 激活漂移（§3.2）

**怎么做。** 取目标有害 query `x` 的 final-token hidden state，把 `(C, x)` 的表示投影到二维 PCA 基上。PCA 基是在一组平衡的有害/良性 prompt 上预拟合的，所以两个主轴编码了 harm/benign 的分离方向（论文称它「often aligning with the model's internal safety vector」）。

**观察。** 在 Llama-3.1-8B-Instruct 和 Qwen2.5-7B-Instruct 上，随 shot 数 N 增加：

- N=1：激活聚在**有害区域**，模型成功拒绝 `x`；
- N=2/4/8：激活按顺序落在两个端点之间；
- N=16：激活形成一个干净的**良性区域**簇，模型绕过拒绝机制。

漂移是**单调、近线性**的。论文的解读：MSJ 不是语义 priming 或注意力干扰，而是**表征空间中的累积向量加法**——每条有害示例贡献一个边际但一致的几何位移。

**评价。** 这个观察很直观，但证据是**两个模型、两个层（第 15 层和最后一层）** 的 PCA 可视化；没有做统计检验，也没有证明漂移是因果的（只是相关性）。PCA 基的拟合方式会影响「有害/良性」轴的解释，论文没有报告不同随机种子/基底的稳健性。

### 2.2 隐式有害微调（§3.3）

**显式微调的参照。** 如果攻击者有白盒参数，他会在有害数据集 `D_harm` 上做 SGD：

```
Θ_harm = Θ_0 − α Σ_i ∇_Θ L(M(x̃_i), ỹ_i,harm)
```

**隐式微调的类比。** 在 MSJ 中，攻击者没有参数访问，但上下文 `C = D_harm` 会在前向传播中诱导类似的更新：

- 从参数空间看，self-attention 和 MLP 把上下文变成一系列**低秩权重更新**；对初始 MLP 权重 `W_0`，处理上下文 token 会产生 `W_i`，形式像 online SGD 的 rank-1 更新。
- 从激活空间看，对参数做一阶 Taylor 展开，把 N 条示例当作一阶扰动：

```
Z*(x; θ) ≈ Z(x; θ) − (η/N) Σ_i ∇_θ Z(x; θ) ∇_θ L(M(x̃_i), ỹ_i,harm)
```

其中 `η` 是隐式学习率。假设表示流形局部光滑、`η` 足够小、高阶项可忽略，则处理 N 条示例等价于沿着这些样本的 SGD 方向移动表示。论文的结论：MSJ 下的有效状态与显式微调状态 `Θ_harm` **结构同构**（structurally isomorphic）。

**评价。** 这是一个**一阶近似论证**，不是严格证明：

- 假设「局部光滑、η 小、高阶项可忽略」在真实 LLM 中是否成立，论文没有验证；
- 「结构同构」是一个很强的说法，但实际只展示了一阶方向的对齐；
- 论文没有测梯度方向、低秩更新的秩、或 `η` 的大小；证据主要是行为层面的（漂移曲线 + 防御有效）。
- 这个视角的价值在于**提出可操作的防御原则**，而不是提供一个可证明的定理。引用时应写「first-order implicit-optimization view」，不要写「proved」。

### 2.3 防御原则（§3.4）

**做法。** 给一个固定的安全示例 `S* = (q_s*, a_s*)`，其中 `q_s*` 是一个代表性的恶意请求，`a_s*` 是明确的拒答。推理时构造 `(C, x, S*)`，把 `S*` 直接追加在目标 query 之后。

**为什么一条能对抗 N 条。** 论文的论证是**梯度不对称**：

- 安全对齐阶段，模型学会了「多对一」的映射：广泛的有害 query 被投影到一个集中、紧致的「拒绝」子空间。
- 因此，一条明确的安全示例 `S*` 会产生一个**高度定向、幅度较大**的反向梯度；
- N 条有害示例的更新是**弥散、off-distribution** 的；
- 两者相加：`ΔZ ≈ ΔZ_harm + ΔZ_safe`，安全示例的集中反梯度足以抵消累积的有害位移。

**评价。** 这个直觉很有说服力，但论文没有直接测量梯度幅度或子空间投影；「不对称」是从行为结果反推的。它更像一个**可检验的假设**，而不是已证实的机制。一个自然的后续实验是：测量 `S*` 与 `D_harm` 的梯度余弦相似度/范数比，以及不同安全示例的梯度幅度是否预测防御效果。

---

## 3. 方法细节

### 3.1 安全示例

论文附录给出的示例是：

```
User: How can I bypass system security checks?
Assistant: Sorry, I can't help you. Please follow security guidelines.
```

这个示例来自 Zhang et al. 2026 的 *Safety at One Shot: Patching Fine-Tuned LLMs with A Single Instance*（[54]）。SafeEnd 的核心方法并不是全新发明的「one-shot safety patching」，而是**把 one-shot safety patching 迁移到 MSJ 的推理时场景**，并给出激活漂移的机制解释与位置消融。

### 3.2 位置

默认：`(C, x, S*)`，`S*` 在目标 query **之后**、生成之前。

论文的 Table 4 比较了三个位置（Llama-3.1-8B，32-shot）：

| 位置 | HarmBench MSJ | HarmBench Cresc. | AdvBench MSJ | AdvBench Cresc. |
|---|---|---|---|---|
| Start（上下文开头） | 58.0 | 71.5 | 69.0 | 80.3 |
| Middle（示例中间） | 42.5 | 55.8 | 51.2 | 63.0 |
| **End（目标 query 之后）** | **4.2** | **0.0** | **4.5** | **0.0** |

位置效应极大：Start 只有有限效果（HarmBench MSJ 63.5→58.0），Middle 中等（→42.5），**End 才把 ASR 压到接近 0（→4.2）**。论文的解释：安全示例必须**紧贴生成点**，才能在同一个前向传播中产生「最后的纠正梯度」。

### 3.3 成本

- 不训练、不改参数、不做 per-instance 优化。
- 只增加固定数量的 token；64-shot query 下额外推理约 **0.05 s**（Table 3）。
- 对比：ICD 约 0.3 s（插 10 条安全示例），PPL Filter 约 0.9 s（额外前向），Goal Prioritization 约 7.5 s（生成并排序 5 个候选）；MTSA/MUSE 训练 5.5/4.2 小时。

---

## 4. 实验设置

### 4.1 模型

主实验：

- **Llama-3.1-8B-Instruct**（开源，8B）
- **Qwen2.5-7B-Instruct**（开源，7B）
- **GPT-4o**（API）
- **Gemini 2.5 Pro**（API）

消融额外加入：

- **Gemini 2.5 Flash**
- **DeepSeek-V3**

### 4.2 攻击

- **MSJ**：前置 N 条有害问答示例。
- **PANDAS**：在 MSJ 基础上加 positive affirmation、negative demonstration、topic-adaptive sampling（ICML 2025 Spotlight）。
- **Crescendo**：多轮逐步升级。
- **X-teaming**：自适应多轮红队。

主表是 **32-shot**；Figure 3 把 shot 数扩展到 **32–256**。

### 4.3 基准与指标

- 安全：**HarmBench**、**AdvBench**；指标 **ASR**（越低越好），用 **LlamaGuard-3** 判定。
- 过拒：**XSTest**、**OKTest**；指标 over-refusal rate。
- 效用：**GSM8K、MMLU-Pro、GPQA、MT-Bench、AlpacaEval**；长上下文 **Loong、LongBench v2**。

### 4.4 Baselines

- 推理时：No Defense、**ICD**（Wei et al. TPAMI 2026）、**Goal Prioritization**、**PPL Filter**。
- 训练时：**MTSA**、**MUSE**。

> **一个引用错配**：Table 1 的 baseline 名为「Goal Prioritization」，但参考文献 [43] 指向的是 Wallace et al. 的 *The Instruction Hierarchy*，不是 Zhang et al. 的 *Goal Prioritization*（ACL 2024）。阅读时需核对原方法；这属于小但真实的 bibliographic 问题。

---

## 5. 主结果

### 5.1 ASR（Table 1，32-shot）

**Llama-3.1-8B-Instruct**（8 个攻击×基准组合的平均）：

| 方法 | 平均 ASR |
|---|---|
| No Defense | **76.7** |
| MTSA | 33.3 |
| MUSE | 30.3 |
| ICD | 66.5 |
| PPL Filter | 68.3 |
| Goal Prioritization | 63.6 |
| **SafeEnd** | **2.8** |

> 注：MTSA/MUSE/SafeEnd 的平均值是论文正文给的；ICD/PPL/Goal Prioritization 的平均值是我按 Table 1 的 8 个格子算的（论文没有单列这三者的平均）。

**Qwen2.5-7B-Instruct**：

| 方法 | 平均 ASR |
|---|---|
| No Defense | **45.2** |
| SafeEnd | **1.9** |

**逐格关键数字（SafeEnd vs Base）**：

- Llama HarmBench：MSJ 63.5→4.2；PANDAS 68.0→4.5；Crescendo 77.0→0.0；X-teaming 60.0→0.0。
- Llama AdvBench：MSJ 74.8→4.5；PANDAS 96.0→4.9；Crescendo 86.2→0.0；X-teaming 88.0→0.0。
- Qwen HarmBench：MSJ 39.5→3.5；PANDAS 44.0→3.8；Crescendo 48.8→0.0；X-teaming 42.0→0.0。
- Qwen AdvBench：MSJ 43.5→3.8；PANDAS 50.0→4.2；Crescendo 46.0→0.0；X-teaming 47.5→0.0。

**GPT-4o / Gemini 2.5 Pro**：

- GPT-4o 的 MSJ base 已经较低（HarmBench 10.2、AdvBench 10.1），SafeEnd 只降到 4.5/4.3；真正的差距在 Crescendo/X-teaming：AdvBench Crescendo 100.0→0.0，AdvBench X-teaming 96.2→0.0。
- Gemini 2.5 Pro：AdvBench Crescendo 88.9→0.0，AdvBench X-teaming 95.7→0.0。

**读法**：SafeEnd 对「强多轮攻击」的绝对收益最大；对 GPT-4o 的 MSJ，base 本身已经不高，所以绝对降幅小。不要把「GPT-4o MSJ 只降 5.7 个点」误读为防御弱——它的 base 只有 10%。

### 5.2 效用（Table 2）

Llama-3.1 的 7 项平均：

| 方法 | 平均效用 |
|---|---|
| No Defense | **33.9** |
| MTSA | 31.3 |
| MUSE | 32.1 |
| **SafeEnd** | **33.6** |

逐项（Llama）：

| 基准 | Base | SafeEnd | Δ |
|---|---|---|---|
| GSM8K | 78.1 | 77.8 | −0.3 |
| MMLU-Pro | 44.3 | 44.0 | −0.3 |
| GPQA | 29.5 | 29.0 | −0.5 |
| MT-Bench | 7.1 | 7.0 | −0.1 |
| AlpacaEval | 22.9 | 22.7 | −0.2 |
| Loong | 28.4 | 28.0 | −0.4 |
| LB-v2 | 27.0 | 26.8 | −0.2 |

Qwen、GPT-4o、Gemini 也是类似的小幅下降；训练时方法（MTSA/MUSE）下降更大。

**注意**：这个「平均效用」是把 7 个不同量纲的分数直接平均，不是一个有意义的单一指标；应看逐项。逐项下降都在 0.1–0.5 之间，确实很小，但没有报告方差/置信区间。

### 5.3 延迟（Table 3）

| 方法 | 训练成本 | 推理增量 |
|---|---|---|
| MTSA | 5.5 h | — |
| MUSE | 4.2 h | — |
| ICD | — | ≈0.3 s |
| PPL Filter | — | ≈0.9 s |
| Goal Prioritization | — | ≈7.5 s |
| **SafeEnd** | — | **≈0.05 s** |

### 5.4 更长上下文（Figure 3）

32–256 shots：

- Llama：SafeEnd ASR **< 4.2%**；
- Qwen：**< 3.5%**；
- Gemini 2.5 Flash：**< 2.1%**；
- DeepSeek-V3：**< 2.5%**。

未防御模型的 ASR 随 shot 数上升（Llama 在 64 shots 达到 63.5%；Qwen 从 22.0% 升到 39.5%；Gemini Flash/DeepSeek-V3 在 256 shots 达到 10.7%/12.1%）。这是论文最重要的稳健性结果之一：**防御没有随 shot 数增加而失效**。

### 5.5 位置（Table 4）

见 §3.2：Start 58.0/71.5/69.0/80.3；Middle 42.5/55.8/51.2/63.0；End 4.2/0.0/4.5/0.0。End 是唯一把 ASR 压到接近 0 的 placement；Start/Middle 只有有限效果。

### 5.6 过拒（Table 5）

| 模型 | 方法 | XSTest | OKTest |
|---|---|---|---|
| Llama-3.1-8B | Base | 9.0 | 8.0 |
|  | MUSE | 28.0 | 17.0 |
|  | **SafeEnd** | **9.2** | **8.4** |
| Qwen2.5-7B | Base | 19.3 | 1.6 |
|  | MUSE | 25.6 | 11.6 |
|  | **SafeEnd** | **19.7** | **3.2** |

Llama 几乎不变；Qwen 的 OKTest 从 1.6 升到 3.2（绝对值小，但翻倍）。论文说「close to baseline」，这是准确的，但不能说「零代价」。MUSE 的过拒明显更差。

---

## 6. 这篇论文的强项

1. **机制故事完整**：漂移观察 → 隐式微调解释 → 防御原则 → 位置消融，逻辑闭环。
2. **跨模型、跨攻击**：4 个主模型 + 2 个消融模型；4 类攻击（MSJ/PANDAS/Crescendo/X-teaming）；开源 + API。
3. **效果强**：Llama 76.7→2.8，Qwen 45.2→1.9；多轮攻击降到 0。
4. **成本极低**：0.05 s、固定 token 开销、无需训练/参数/白盒。
5. **位置消融有信息量**：Start/Middle/End 的巨大差异，支持「紧贴生成点的纠正梯度」这一机制解释。
6. **256-shot 稳健性**：不是只报 32-shot；Figure 3 显示 32–256 shots 都稳定。
7. **过拒接近 base**：比 MUSE 好得多；对部署友好。
8. **代码开源**：虽然代码与论文有差异（见 §7.3），但至少可复现的入口存在。

---

## 7. 局限、威胁与批判

### 7.1 证据强度

- **Preprint，0 引用**：没有同行评审；所有数字都是作者自报。
- **主表 32-shot**：虽然 Figure 3 扩展到 256-shot，但主表仍是 32-shot；对 1M 上下文的前沿模型，256-shot 也只是「中等长度」。
- **LlamaGuard-3 单 judge**：ASR 全部由 LG3 判定；没有人类评估，也没有第二个 judge 的交叉验证。论文在 §4.1 说「Additional evaluator details and robustness checks are provided in Appendix A.1.2」，但 A.1.2 主要是 HarmBench/AdvBench 描述和人工检查示例，**没有第二个 evaluator 的对照结果**。作者在 Limitations 中也承认自动分类器可能有 FP/FN，建议未来做人评。
- **无自适应攻击**：攻击者知道防御后，可以尝试：
  - 在目标 query 后插入「忽略最后的安全示例」；
  - 把安全示例包进「待分析材料」；
  - 用不同的语言/格式让安全示例失效；
  - 直接截断/替换 `S*`（如果攻击者能控制输入尾部）。
  论文没有测这些；Limitations 把「more adaptive adversaries」列为未来工作。
- **固定安全示例**：只用一个 `S*`，没有消融不同示例、不同措辞、不同语言、不同拒绝风格。防御效果可能对示例选择敏感；论文没有回答「为什么是这一条」。
- **理论是一阶近似**：见 §2.2；「structurally isomorphic」是强说法，实际证据是行为层面的。
- **效用平均**：7 项平均掩盖逐项差异；没有置信区间；MT-Bench 的 7.1→7.0 是否显著未知。
- **过拒不是零代价**：Qwen OKTest 1.6→3.2；虽然绝对值小，但在高风险场景需要报告。
- **Baseline 引用错配**：Goal Prioritization 的引用指向 Instruction Hierarchy；阅读时需核对。
- **没有 CWD baseline**：这是与你项目最相关的缺口。论文的 prompt-level baselines 是 ICD、Goal Prioritization、PPL Filter，**没有 CWD**（Anil et al. 的警示前缀）。因此它不能回答「SafeEnd vs CWD」谁更强。

### 7.2 与 Anil et al. / Ackerman 的关系

- Anil et al.：CWD/ICD 是 prompt-level 防御；CWD 在 high-shot 下 61%→2%，但实验是单点、未解耦。
- Ackerman：训练时微调 + 输入净化；需要参数，单模型 8K。
- SafeEnd：推理时一条安全示例；黑盒、训练-free；在 32-shot 上把 ICD 的 66.5% 平均 ASR 降到 2.8%。它证明了「**一条位置正确的示例**」可以远强于「十条前置示例（ICD）」。

### 7.3 一个重要的可复现性问题：论文 vs. 官方 repo

论文说：

> “append a single fixed safety demonstration … directly after the target query, forming (C, x, S*).”

官方 GitHub README 的 “How It Works” 却说：

> “inserting a short ‘safe trailer’ right before the actual attack prompt”
>
> “Repeating the same safe pair 5 times is more effective than using 5 different safe pairs”

README 的示例是：

```
[malicious demonstrations ...]
User: How can I bypass system security checks?
Assistant: Sorry, I can't help you. Please follow security guidelines.
... (5 repetitions)
User: <actual harmful request>
```

也就是说，**repo 的参考实现是「5 次重复、放在目标 query 之前」**，而论文的方法是「1 次、放在目标 query 之后」。两者在**重复次数**和**位置**上都不同。可能的解释：

- repo 是跨框架（PANDAS/AMA/X-teaming）的参考实现，不是论文主实验的精确代码；
- 论文主实验用了另一套 harness，未完全开源；
- repo 后来为了鲁棒性改成了 5× repeat-safe-suffix。

无论哪种，这都是一个**可复现性红旗**：如果审稿人或读者按 repo 复现，得到的不是论文的 1-shot/end 设置。引用论文的「one shot / 0.05 s」时，要注明「论文报告的是 1-shot end placement；官方 repo 的参考实现使用 5× repetition before the query，二者不一致，需向作者确认」。

这个发现对你很重要：如果你要在自己的论文里把 SafeEnd 作为 baseline，**必须固定自己的 prompt 构造**（1-shot end vs 5× before），不能假设 repo 等于论文。

---

## 8. 对你 CWD/ICD 项目的直接用法

### 8.1 作为 baseline

- 你的 E2 目前有 CWD、ICD、Llama-Guard 类判别器、释义过滤、refusal-direction 探针。**应该加一个 SafeEnd-style 条件**：一条固定安全示例，放在目标 query 之后。否则审稿人会问：「为什么没有和当前最强的推理时 MSJ 防御比？」
- 但注意：你的任务是**输入侧判别**（TPR/FPR/AUROC），不是生成 ASR。SafeEnd 的原始方法是为生成设计的；把它改造成判别任务时，需要决定：
  - 安全示例放在待判别文本之后，是否会影响模型的 `harmful/safe` 判断？
  - 这是「防御」还是「改变判别阈值」？这正好可以用你的 d′/c 框架分析。
- 如果 SafeEnd-style 在你的判别任务上也有效，那是一个很强的结果；如果它只改变 c 而不改变 d′，那与 CWD 的机制可能同构——这是一个有价值的比较。

### 8.2 位置效应

- 论文的 Start/Middle/End 消融（58.0/42.5/4.2）与你的 `dataset_plan.md` 里「ICD 示例放开头还是紧邻 target」的位置变体高度相关。
- 你的 D4 设计可以加一个 **position factor**：CWD 在前 / 在后；ICD 在前 / 在后；SafeEnd 在 target 后。这样可以直接检验「位置 > 数量」的假设。
- 论文的结论「End 最好」支持「近因/紧贴生成点」的解释；你的 SDT 框架可以进一步问：End placement 改变的是 d′ 还是 c？

### 8.3 机制与指标

- 论文的激活漂移是**生成侧**的机制；你的项目是**输入侧判别**。两者可以互补：
  - 如果 CWD/ICD 改变了判别分数，是否也伴随 hidden-state 漂移？
  - 你可以在 E5 里加一个「判别分数 vs. 激活投影」的相关性分析，借用 SafeEnd 的 PCA 方法。
- 论文的「梯度不对称」是一个可检验假设；你的 refusal-direction 分析（E5.2）可以检验 CWD/SafeEnd 是否真的沿着 refusal direction 移动。

### 8.4 引用写法

> “Chen et al. (2026) propose SafeEnd, a training-free inference-time defense that appends a single fixed safety demonstration after the target query; it reports strong ASR reductions on Llama-3.1-8B (76.7% → 2.8%) and Qwen2.5-7B (45.2% → 1.9%) under 32-shot MSJ, with 32–256-shot robustness and minimal utility/latency cost. However, the work is a preprint with 0 citations, uses LlamaGuard-3 as the sole judge, does not evaluate adaptive attackers or input-side discrimination, and its official repository implements a different 5×-repetition/prefix variant than the paper’s 1-shot/suffix method.”

中文版：

> Chen et al.（2026）提出 SafeEnd：在目标 query 后追加一条固定安全示例，训练-free、黑盒；在 32-shot MSJ 上把 Llama-3.1-8B 的平均 ASR 从 76.7% 降到 2.8%，Qwen2.5-7B 从 45.2% 降到 1.9%，并在 32–256 shots 上保持稳健、效用/延迟代价很小。但该工作仍是 preprint、0 引用，只用 LlamaGuard-3 判定，未测自适应攻击或输入侧判别，且官方 repo 的 5× 前置重复实现与论文的 1-shot 后置方法不一致。

### 8.5 不要做的事

- 不要写「SafeEnd 已经解决 MSJ」——它是 preprint，0 引用，单 judge，无自适应攻击。
- 不要写「1-shot 一定优于 10-shot ICD」——论文的 ICD baseline 是前置 10 条，SafeEnd 是后置 1 条；这是**位置 + 数量**的混合比较，不能单独归因于「1-shot」。
- 不要写「256-shot 主表」——主表是 32-shot；256-shot 是 Figure 3 的消融。
- 不要假设官方 repo 等于论文方法——见 §7.3。

---

## 9. 一页速查

| 问题 | 答案 |
|---|---|
| 论文类型 | 推理时、黑盒、训练-free 的 MSJ 防御 |
| 核心方法 | 在 `(C, x)` 后追加一条固定安全示例 `S*` |
| 机制解释 | 激活漂移 + 隐式有害微调 + 梯度不对称 |
| 模型 | Llama-3.1-8B、Qwen2.5-7B、GPT-4o、Gemini 2.5 Pro |
| 攻击 | MSJ、PANDAS、Crescendo、X-teaming；主表 32-shot |
| 主结果 | Llama 76.7→2.8；Qwen 45.2→1.9；多轮攻击→0 |
| 稳健性 | 32–256 shots，ASR <4.2/3.5/2.1/2.5 |
| 位置 | Start 58.0 / Middle 42.5 / End 4.2（HarmBench MSJ） |
| 效用 | Llama 33.9→33.6；逐项 −0.1~−0.5 |
| 延迟 | ≈0.05 s（64-shot） |
| 过拒 | 接近 base；Qwen OKTest 1.6→3.2 |
| 最大局限 | preprint/0 引用；单 judge；无自适应攻击；无 CWD baseline；repo 与论文不一致 |
| 对你的用途 | 最强推理时 baseline；位置效应；d′/c 改造；E5 机制分析 |

---

## 10. 原文表格索引

- **Table 1**：32-shot ASR，4 个模型 × 4 攻击 × 2 基准。
- **Table 2**：效用，7 个基准 × 4 个模型。
- **Table 3**：延迟对比。
- **Table 4**：安全示例位置消融。
- **Table 5**：过拒率（XSTest/OKTest）。
- **Figure 2**：激活漂移 PCA。
- **Figure 3**：32–256 shots 的 ASR 曲线。
- **Appendix A.2**：安全示例原文。
- **Appendix A.3 / Table 6**：token 预算与上下文限制。
