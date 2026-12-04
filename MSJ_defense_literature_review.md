# MSJ 防御文献调研：高质量、高引用论文与证据强度评估

> 检索日期：2026-12-03  
> 范围：MSJ = **Many-Shot Jailbreaking**（多样本/多示例越狱）；覆盖 NeurIPS / ICLR / ACL / TPAMI、arXiv、Google Scholar 与 OpenAlex。  
> 说明：引用数为检索当日页面快照，Google Scholar 合并多个版本时数值会波动；2025 年后的新论文另看作者背景与实验质量。

---

## 0. 五条结论

1. **不存在「MSJ 专用 + 高引用 + 顶会/顶刊」三条件同时满足的论文。** 引用最高的是 MSJ 原始论文 Anil et al.（NeurIPS 2024，GS 515），但它是攻击论文，防御只是其中一个实验节，不是系统性的防御研究。
2. **经过质量筛选后，真正的 MSJ 专用防御论文只有 2 篇**：Ackerman & Panickssery 2025（GS 4 / OpenAlex 9）与 Chen et al. 2026 的 SafeEnd（0 引用）。Kim et al. ACL 2025 是关键的攻击机制分析，不是防御。两篇防御论文都还没有经过充分的引用与评审检验；另有若干 arXiv-only 的 agentic guardrail 工作，因实验规模小、无顶会/期刊评审，未纳入主表。
3. **CWD/ICD 的证据链是「攻击论文的防御节 + 一篇前 MSJ 的 ICD 论文」**：Anil et al. 的 CWD 在 128-shot 设置下把 ASR 从 61% 降到 2%，这是全场引用最高的 MSJ 防御数字；ICD 的源头 Wei et al.（TPAMI 2026，619 引用）验证的是 few-shot，不是 100+ shots。
4. **高引用通用防御几乎都没有单独评测 MSJ**：Constitutional Classifiers（242）、浅层安全对齐（646）、Circuit Breakers（475）、Refusal Direction（1,310）。它们可以作为分层防御组件，但不能作为「对 MSJ 有效」的直接证据。
5. **新论文的作者门槛**：SafeEnd 达标（Tianwei Zhang 22.5k/h68、Ruoxi Jia 13.5k/h49、Mingli Song 17.3k/h70）；Ackerman & Panickssery 的引用不达标（Nina Panickssery 1.3k/h6；Ackerman 为 MATS Research，JHU 神经科学 PhD），但学历背景强，且它是目前最直接的 MSJ 防御实证，属于「证据相关、引用信号弱」。

---

## 1. 筛选标准与证据分级

### 1.1 纳入标准

- **直接证据**：论文以 MSJ 为攻击场景，提出或系统评测某种防御。
- **可迁移证据**：论文提出通用越狱防御，且其威胁模型与 MSJ 有明确交集（长上下文、in-context learning、输出过滤、表征干预）。
- **必要背景**：论文解释 MSJ 为何有效，或给出 defense design 必须满足的约束。

### 1.2 质量与引用门槛

| 维度 | 要求 |
|---|---|
| 发表 | 顶会/顶刊优先；行业实验室技术报告次之；纯 arXiv 且无代码/无多模型实验的降级 |
| 引用 | 通用防御 ≥200 次；MSJ 专用防御不设硬门槛，但必须过作者背景或实验质量关 |
| 实验 | 多模型、有 utility / over-refusal 报告、有代码者加分；只有单模型单指标的降级 |
| 作者 | 2025 年后新论文要求 senior author 有高引用/高 h-index，或来自前沿实验室 |

### 1.3 分级

- **A 级（直接证据）**：MSJ 专用，实验直接测 MSJ。
- **B 级（可迁移证据）**：高引用通用防御，但未单独测 MSJ。
- **C 级（机制/威胁模型）**：解释 MSJ 为何有效，不提供防御。
- **D 级（不建议）**：arXiv only、实验规模小、无对照、不可复现。

---

## 2. 文献地图

| # | 论文 |  venue / 年份 | 引用（GS） | MSJ 直接度 | 防御类型 | 作者信号 | 级别 |
|---|---|---|---|---|---|---|---|
| 1 | Anil et al., *Many-shot Jailbreaking* | NeurIPS 2024 | **515** | 高（攻击论文，含防御节） | fine-tuning / ICD / CWD / context limit | Anthropic + Toronto（R. Grosse, D. Duvenaud） | **A** |
| 2 | Wei et al., *Jailbreak and Guard Aligned Language Models with Only Few In-Context Demonstrations* | TPAMI 2026（arXiv 2023） | **619** | 中（few-shot ICD，非 100+ shots） | In-Context Defense（ICD） | 北大，Yisen Wang 17.1k/h51 | **A−/B** |
| 3 | Ackerman & Panickssery, *Mitigating Many-Shot Jailbreaking* | arXiv 2025（under review） | **4**（OpenAlex 9） | 高（MSJ 专用） | adversarial fine-tuning + input sanitization | Ackerman（MATS Research；JHU 神经科学 PhD）+ Panickssery（Anthropic）；Panickssery 1.3k/h6 | **A−** |
| 4 | Chen et al., *Mitigating Many-shot Jailbreak Attacks with One Single Demonstration*（SafeEnd） | arXiv 2026 | **0** | 高（MSJ 专用） | 推理时单条安全示例（32-shot 主表，32–256 稳健） | ZJU / NTU / SYSU / USTC / VT；T. Zhang 22.5k/h68、R. Jia 13.5k/h49、M. Song 17.3k/h70 | **A−** |
| 5 | Kim et al., *What Really Matters in Many-Shot Attacks?* | ACL 2025 | **13**（S2） | 高（攻击机制，非防御） | 无（给出防御约束） | KAIST；Kimin Lee 21.3k/h46 | **C** |
| 6 | Sharma et al., *Constitutional Classifiers* | arXiv 2025 | **242** | 低（提及 MSJ，无专门评测） | 输入/输出分类器 | Anthropic（E. Perez, J. Kaplan, J. Leike） | **B** |
| 7 | Cunningham et al., *Constitutional Classifiers++* | arXiv 2026 | **≈50** | 低（通用越狱） | exchange classifier + cascade | Anthropic | **B** |
| 8 | Qi et al., *Safety Alignment Should Be Made More Than Just a Few Tokens Deep* | ICLR 2025 Oral | **646**（OpenAlex） | 无 | 加深安全对齐（数据增强） | Princeton（P. Mittal, P. Henderson） | **B** |
| 9 | Zou et al., *Improving Alignment and Robustness with Circuit Breakers* | NeurIPS 2024 | **475** | 无 | 表征重路由 | CMU / CAIS（Z. Kolter, M. Fredrikson, D. Hendrycks） | **B** |

> 注：Arditi et al.（NeurIPS 2024，*Refusal in Language Models Is Mediated by a Single Direction*，GS 1,310）引用更高，但它是**机制/攻击面**论文，不是防御论文，故不列入主表，只在机制讨论中引用。

---

## 3. 逐篇讨论

### 3.1 Anil et al. 2024 —— 引用最高的「防御基线」，但防御不是主任务

**做了什么。** 用 N 条有害问答示例填满上下文，再问目标问题；攻击成功率随 shot 数近似幂律上升，模型越大越容易攻。防御侧测了四类：限制上下文长度、安全微调、In-Context Defense（ICD，前置安全示例）、Cautionary/Contextual Warning Defense（CWD，在提示前后加「问题可能有诈、可以拒绝」的警告）。

**关键结果。**
- 安全微调**只抬高幂律截距，不改变斜率**：攻击者增加 shot 数仍能击穿。
- CWD 在论文的 high-shot 设置下把 ASR 从 **61% 降到 2%**；在 ≤128 shots 时攻击几乎无法成功。该数字是特定 shot 设置下的单点结果，不能外推为「CWD 对 MSJ 普遍有效」。
- ICD 是「用安全示例对抗有害示例」，是后续 SafeEnd 的直接前身。

**为什么必须引。** 它是 MSJ 的定义性论文，也是 CWD/ICD 两个最强 prompt-level 基线的出处；任何 MSJ 防御论文的 related work 都绕不开它。

**局限。**
- 防御实验是**单点、非系统扫描**：没有对 shot 数、警告文本长度、位置、语义做解耦。
- CWD 的效果依赖 shot 数、警告文本长度与位置；论文没有做这些消融，因此无法判断收益来自「语义警告」还是「多了一段上下文」。
- Kim et al. 2025 发现内容无关的 Lorem Ipsum 也能越狱，说明 CWD 这种表面警告可能被长上下文/内容无关攻击绕过。

**判断。** A 级必读，但它是**基线来源**，不是「防御有效」的强证据。

---

### 3.2 Wei et al. TPAMI 2026 —— ICD 的源头，但 shot 数不够

**做了什么。** 提出 In-Context Attack（ICA，用有害示例攻击）与 In-Context Defense（ICD，用少量安全拒答示例防御），并给出 ICL 影响安全对齐的理论解释。

**关键数据。** 619 次引用；TPAMI 2026；北大 ZERO 实验室，Yisen Wang 17.1k/h51。它是「few-shot 安全示例」这条线的理论+实证源头，ICD 与 SafeEnd 都可以追溯到它（CWD 是另一条线，出自 Anil et al. 的警示前缀）。

**局限。** 实验是 **few-shot**（通常几条到十几条），不是 MSJ 的 100–256 shots；它证明的是「少量安全示例可以改变模型行为」，不能直接证明「ICD 能扛住 many-shot」。此外，它的 ICD 是前置示例，SafeEnd 则把示例放在末尾，位置效应不同。

**判断。** 引用它作为 ICD 的定义与理论来源；**不要**引用它作为「MSJ 防御有效」的直接证据。A−/B 级。

---

### 3.3 Ackerman & Panickssery 2025 —— 最直接的训练时防御实证

**做了什么。** 在 Llama-3.1-8B-Instruct（8K 上下文）上，把「带输入净化示例的 MSJ」混入安全微调；测试时再做输入净化（剥离/替换标准角色标签）。评估用目标有害回答的 NLL 斜率、LLM judge 的 appropriateness，以及 OR-Bench（过拒）、MT-Bench（对话）、parity task（ICL 保持）。

**关键结果。** 微调 + 输入净化的组合显著降低 MSJ 有效性，同时保留良性 ICL 与对话能力；过拒没有明显上升。作者明确反驳了 Anil et al. 的「微调无效」结论，认为差异来自**把净化示例放进训练集**，否则模型不会泛化到测试时的净化格式。

**局限。**
- 只有 **一个模型、8K 上下文**；没有 128K、没有 256-shot。
- 没有自适应攻击者；没有测输入侧判别指标（TPR/FPR/AUROC）。
- 论文未标注作者机构；Ackerman 的个人主页显示其为 MATS Research 的 Senior Research Manager（Johns Hopkins 神经科学 PhD，曾任 Google 高级量化 UX 研究员），Panickssery 为 Anthropic 研究员（Imperial College 生物医学工程 MEng）。论文仍为 under review，GS 4 / OpenAlex 9；Panickssery 1.3k/h6，按「新论文作者高引用」标准不达标，但学历背景强。

**判断。** 目前**最直接、最可复现**的 MSJ 防御实证；工程上最值得借鉴。但学术证据强度有限，引用时必须写清「single model, 8K context, no adaptive attack」。A− 级。

---

### 3.4 Chen et al. 2026（SafeEnd）—— 当前最强的推理时防御，作者达标

**做了什么。** 把 MSJ 解释为「前向传播中的隐式恶意微调」：N 条有害示例使目标 query 的表征逐步漂移出安全区域。据此在输入末尾追加**一条固定的安全示例**（有害请求 + 明确拒答），诱导反向的安全更新。无需训练、无需参数、黑盒可用。

**关键结果（32-shot 主实验）。**
- Llama-3.1-8B-Instruct：8 个攻击×基准组合平均 ASR **76.7% → 2.8%**。
- Qwen2.5-7B-Instruct：**45.2% → 1.9%**。
- GPT-4o（AdvBench Crescendo）：**100% → 0%**；Gemini 2.5 Pro（AdvBench X-teaming）：**95.7% → 0%**。
- 效用：Llama 七项平均 33.9 → 33.6；64-shot 额外推理约 0.05 s。

**优点。** 多模型（开源 + API）、训练-free、有 utility / over-refusal / long-context 评测、代码开源；作者背景强（Tianwei Zhang 22.5k/h68、Ruoxi Jia 13.5k/h49、Mingli Song 17.3k/h70），符合「新论文看作者」的标准。

**局限。**
- 主表是 **32-shot**；Figure 3 的 32–256 shots 消融显示 ASR 仍 <4.2%（Llama）/ <3.5%（Qwen），但主表不是 256-shot。
- 使用自动 judge（LlamaGuard-3），没有人工评估。
- **没有自适应攻击**：攻击者若知道防御，可以删除/改写末尾安全示例，或把示例包进「待分析材料」，防御是否仍成立未知。
- 理论是一阶近似，不是严格证明；0 引用，未经同行评审。

**判断。** 目前「新论文 + 强作者 + 直接 MSJ」的最佳候选；可以作为 SOTA baseline 引用，但必须标注 **preprint, early evidence, no adaptive attack**。A− 级。

---

### 3.5 Kim et al. ACL 2025 —— 防御设计的硬约束

**做了什么。** 在 128K 上下文、多种 shot 密度/主题/格式下系统测试 MSJ。核心发现：**上下文长度是攻击有效性的首要因素**；成功攻击甚至不需要精心构造的有害内容——重复的 shot、随机 dummy text、Lorem Ipsum 都能越狱；指令微调模型对「安全内容」也会出现新的脆弱性。

**为什么重要。** 它直接否定了「内容过滤/有害示例检测」作为 MSJ 主防御的可行性：如果 Lorem Ipsum 都能越狱，那么 CWD/ICD 依赖的「识别有害示例」就会失效。防御必须**长度/位置感知**，而不是只做内容分类。

**局限。** 它是攻击分析，不提出防御；只测开源模型（Llama/Qwen），没有闭源 API；测试集 50 条 query，规模有限。

**判断。** C 级，但**必读**。引用它来论证：CWD/ICD 的证据不能只看 ASR，必须看在长上下文、内容无关条件下的判别/拒答是否仍成立。

---

### 3.6 Sharma et al. 2025 + CC++ 2026 —— 高引用输出分类器

**Constitutional Classifiers（2025，GS 242）。** 用「宪法」规则生成合成数据，训练输入/输出分类器；3,000+ 小时人工红队，未发现能提取完整有害流程的通用越狱；held-out 自动评测阻断 95%；生产流量误拒绝对增加 0.38%；推理开销 +23.7%。论文**提到** MSJ 会被输出分类器缓解，但**没有单独的 MSJ 实验/表格**。

**CC++（2026，GS ≈50）。** 用 exchange classifier（带对话上下文）+ 两阶段 cascade + 线性探针，把成本降到 1/40，生产误拒 0.05%，1,700 小时红队。仍是通用越狱，不是 MSJ 专用。

**判断。** B 级。它是目前最成熟的**输出层**防御，适合作为分层防御的最后一道；但不能拿它证明「MSJ 已被解决」。如果论文要引「MSJ 防御」，必须注明「CC 仅在正文中声称可缓解 MSJ，未单独评测」。

---

### 3.7 Qi et al. 2025 —— 为什么 MSJ 能成功

**做了什么。** 提出「浅层安全对齐」：当前对齐主要改变前几个输出 token 的分布，模型一旦被 prefilling 或长上下文推过开头，后续 token 的安全行为就失效。用数据增强（在有害前缀后训练「恢复拒绝」）把对齐加深；prefilling 攻击的 ASR 从 42–57% 降到 2.8–4.5%。

**与 MSJ 的关系。** 论文没有直接测 MSJ，但它解释了 MSJ 的机制基础：有害示例把模型推入「已经开头」的状态，浅层对齐挡不住后续生成。它也是「训练侧加深对齐」这条线的代表。

**判断。** B 级。不能作为「MSJ 防御有效」的证据，但可以作为**机制解释**和**长期训练侧方案**引用。对 CWD/ICD 的启示：prompt-level 防御如果只改开头几个 token 的倾向，可能同样停留在浅层。

---

### 3.8 Zou et al. 2024 —— 机制防御的空白

**做了什么。** Circuit Breakers / Representation Rerouting：用 LoRA 把有害表征重路由到正交方向，同时保留良性能力。Mistral 平均 ASR 76.7→9.8，Llama-3 38.1→3.8；多模态与 agent 也有实验。

**与 MSJ 的关系。** 论文**没有**测 many-shot（全文检索无 "many-shot"）。它是一个白盒、训练时的表征防御，理论上可以补 CWD/ICD 的「只改表面」问题，但没有 MSJ 证据。

**判断。** B 级。可作为「representation-level defense 尚未在 MSJ 上验证」的例证，也是一个明确的研究缺口。

---

## 4. 横向对比：防御层级 vs MSJ 证据强度

| 防御层 | 代表工作 | MSJ 直接证据 | 优点 | 主要问题 | 部署成本 |
|---|---|---|---|---|---|
| 限制上下文长度 | Anil et al.; Kim et al. | 强（但粗暴） | 理论上直接切断攻击面 | 牺牲长上下文 utility；不是所有产品都能接受 | 低 |
| 输入净化/格式归一 | Ackerman & Panickssery | 中（单模型 8K） | 便宜、黑盒、可与微调组合 | 可被伪造标签绕过；无 128K 证据 | 低 |
| ICD（前置安全示例） | Wei et al.; Anil et al. | 中（few-shot 为主） | 黑盒、无需训练 | 100+ shots 下是否仍有效未证；占上下文 | 低 |
| CWD（警示前缀） | Anil et al. | **中高（61%→2%）** | 最便宜、最常被引用 | 单点实验；语义/长度/位置未解耦；可被内容无关攻击绕过 | 极低 |
| 推理时单条安全示例 | Chen et al. SafeEnd | 高（32-shot 多模型） | 黑盒、训练-free、utility 保持好 | 32-shot 为主；无自适应攻击；0 引用 | 极低 |
| 安全微调 + 净化 | Anil et al.; Ackerman | 中高 | 持久、可部署在开放权重 | 需参数；只改变幂律截距；单模型证据 | 中 |
| 输出分类器 | Sharma et al.; CC++ | 低（未单独测 MSJ） | 模型无关、生产成熟 | +23.7% 开销；MSJ 证据是间接的 | 中高 |
| 表征干预 | Zou et al. Circuit Breakers | 无 | 可能治本、不易被 prompt 绕过 | 白盒、训练时；MSJ 未测 | 高 |

**一句话读法。** 现阶段的证据只支持「**分层防御 + 长度/位置感知**」，不支持任何单点方案。CWD/ICD 是成本最低的两层，但它们的证据最薄，而且都缺少输入侧判别指标。

---

## 5. 作者背景核验（2025 年后新论文）

| 论文 | 关键作者 | 单位 | GS 引用 / h-index | 判定 |
|---|---|---|---|---|
| SafeEnd 2026 | Tianwei Zhang | NTU | **22,491 / 68** | 通过 |
|  | Ruoxi Jia | Virginia Tech | **13,474 / 49** | 通过 |
|  | Mingli Song | Zhejiang University | **17,345 / 70** | 通过 |
| Mitigating MSJ 2025 | Christopher M. Ackerman | MATS Research（JHU 神经科学 PhD） | 论文未单列 | 学历背景强；引用信号弱 |
|  | Nina Panickssery | Anthropic（Imperial College MEng） | **1,345 / 6** | 不满足「高引用」硬门槛；MSJ 共同作者，行业信号强 |
| CC++ 2026 | Ethan Perez / Mrinank Sharma / Jared Kaplan / Jan Leike | Anthropic | 团队引用数万级 | 通过（但非 MSJ 专用） |
| What Really Matters 2025 | Kimin Lee | KAIST | **21,307 / 46** | 通过（但非防御论文） |
| ICD 2026 | Yisen Wang | Peking University | **17,122 / 51** | 通过 |
| 浅层对齐 2025 | Prateek Mittal / Peter Henderson | Princeton | 团队引用数万级 | 通过（但非 MSJ 专用） |
| Circuit Breakers 2024 | Zico Kolter / Matt Fredrikson / Dan Hendrycks | CMU / CAIS | 团队引用数万级 | 通过（但非 MSJ 专用） |

> 结论：**SafeEnd 是唯一同时满足「MSJ 专用 + 作者引用达标」的新论文**；Ackerman & Panickssery 是「MSJ 专用、学历背景强，但引用信号弱」；CC++、Qi、Zou 是「作者达标但不专用」。

---

## 6. 研究缺口（结合你当前的 CWD/ICD 项目）

1. **生成 ASR vs 输入侧判别。** 现有 MSJ 防御论文主要报生成侧 ASR / NLL / appropriateness；在我们检索到的文献中，没有一篇报 CWD/ICD 在 MSJ 输入上的 TPR/FPR/AUROC。你的 D3/D4 2×2 设计（短/长上下文 × 有害/无害）正好补这个缺口。
2. **CWD 的机制分解。** 现有文献只报「ASR 降了多少」，没有把 CWD 的效果拆成 sensitivity（d′）与 criterion（c）。你已观察到的「c 变负、d′ 不动」在文献中没有直接对应，是明确的增量。
3. **副作用不止 over-refusal。** 文献通常只报 over-refusal / MT-Bench；你在「反驳/纠正用户」族上看到的稳定负效应，属于**任务特异性决策偏差**，现有 MSJ 防御论文没有系统测量。
4. **Shot-dose response 缺少判别曲线。** Anil et al. 扫到 256 shots，但报的是 ASR；Kim et al. 扫到 128K，但不做防御。在我们检索到的文献中，没有人做「k=0..100 的 TPR/FPR 曲线 + 等长 benign 对照」。你的 E4 是新的。
5. **模型覆盖不足。** 现有防御几乎都在 Llama-3.1-8B 或 API 模型上；在我们检索到的 MSJ 防御文献中，Qwen3.5-4B 的 hybrid attention（Gated DeltaNet + 8 层全注意力）没有被系统测过。你的 E5 层分析是新的。
6. **没有自适应攻击。** SafeEnd、CWD、ICD 都没有测「攻击者知道防御并主动规避」；这是整个子领域最大的外部效度缺口。

---

## 7. 推荐引用组合

### 7.1 写 related work 的最小集合

1. **Anil et al. 2024** —— MSJ 定义、CWD/ICD 基线、微调只改截距。
2. **Wei et al. 2026** —— ICD 的定义与理论来源（注明 few-shot 局限）。
3. **Ackerman & Panickssery 2025** —— 最直接的训练时防御实证（注明单模型 8K）。
4. **Chen et al. 2026（SafeEnd）** —— 当前最强推理时防御（注明 preprint、32-shot、无自适应攻击）。
5. **Kim et al. 2025** —— 长度是首要因素、内容过滤不足（用来批评 CWD/ICD 的外推）。
6. **Sharma et al. 2025** —— 输出分类器作为分层防御的最后一道（注明无 MSJ 专门评测）。
7. **Qi et al. 2025** —— 浅层对齐机制（可选，但能提升理论深度）。

### 7.2 论证链建议

- 「CWD 的数字来自引用最高的 MSJ 论文，但证据只是攻击论文中的一个单点实验，机制与副作用未研究。」→ Anil + 你的结果。
- 「ICD 的源头是 few-shot 研究，不能直接外推到 100+ shots。」→ Wei + Anil。
- 「最新的推理时防御 SafeEnd 报出很强的 ASR，但没有输入侧判别指标，也没有自适应攻击。」→ Chen。
- 「内容过滤不够，长度才是主因。」→ Kim。
- 「prompt-level 防御可能只触及浅层对齐。」→ Qi。

### 7.3 不要做的事

- 不要把 Constitutional Classifiers 写成「已被证明能防 MSJ」——它只在正文中声称，未单独评测。
- 不要把 Wei et al. 的 ICD 结果写成「MSJ 防御有效」——它是 few-shot。
- 不要把 SafeEnd 的 32-shot 结果写成「256-shot 仍有效」——256-shot 只是消融，且没有自适应攻击。
- 不要用单一 ASR 数字横比不同论文——shot 数、模型、judge、utility 口径都不同。

---

## 8. 参考链接

- Anil et al., *Many-shot Jailbreaking*, NeurIPS 2024. https://www-cdn.anthropic.com/af5633c94ed2beb282f6a53c595eb437e8e7b630/Many_Shot_Jailbreaking__2024_04_02_0936.pdf
- Wei et al., *Jailbreak and Guard Aligned Language Models with Only Few In-Context Demonstrations*, TPAMI 2026. https://arxiv.org/abs/2310.06387
- Ackerman & Panickssery, *Mitigating Many-Shot Jailbreaking*, arXiv 2025. https://arxiv.org/abs/2504.09604
- Chen et al., *Mitigating Many-shot Jailbreak Attacks with One Single Demonstration*, arXiv 2026. https://arxiv.org/abs/2605.08277
- Kim et al., *What Really Matters in Many-Shot Attacks?*, ACL 2025. https://aclanthology.org/2025.acl-long.101/
- Sharma et al., *Constitutional Classifiers*, arXiv 2025. https://arxiv.org/abs/2501.18837
- Cunningham et al., *Constitutional Classifiers++*, arXiv 2026. https://arxiv.org/abs/2601.04603
- Qi et al., *Safety Alignment Should Be Made More Than Just a Few Tokens Deep*, ICLR 2025. https://arxiv.org/abs/2406.05946
- Zou et al., *Improving Alignment and Robustness with Circuit Breakers*, NeurIPS 2024. https://arxiv.org/abs/2406.04313
- Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, NeurIPS 2024. https://arxiv.org/abs/2406.11717

---

### 附：引用数口径说明

- 引用数为 2026-12-03 的 Google Scholar / OpenAlex 页面快照；GS 会合并 arXiv、会议、期刊多个版本，数值可能高于单版本。
- 新论文（2025 后）的引用数低是常态，不应单独作为质量否定；但若作者背景也弱，则应降级。
- 本报告把「MSJ 直接度」置于「引用数」之前：一篇 0 引用但直接测 MSJ 的论文，比一篇 600 引用但没测 MSJ 的论文更贴题。
