# LLM 安全对齐 / 安全微调主流方法调研

> 检索日期：2026-12-04
> 范围：NeurIPS / ICLR / ICML / ACL / CCS / USENIX Security / TPAMI + arXiv + OpenAlex
> 引用口径：**统一取 OpenAlex `cited_by_count` 快照**（同口径可比；一般比 Google Scholar 低 20–40%，不要与 GS 数字混用）
> 说明：本文把 "security finetune" 拆成三条互不通用、评测指标也不同的线，混着写是这一领域最常见的错误。

---

## 0. 七条结论

1. **"把安全写进参数"只有四类手段**：① 偏好优化（RLHF / DPO 系）；② 原则驱动的自我监督（CAI / RLAIF / 审议式对齐）；③ 安全 SFT 数据工程；④ 表征层干预（RepE / Circuit Breaker / LAT / 遗忘）。①② 是"教模型该说什么"，③④ 是"改模型怎么算"。其余工作基本是这四类的组合或工程化。

2. **引用最高的从来不是"安全专用"方法，而是通用对齐算法**：Llama 2（24,979）、DPO（13,131）、InstructGPT（10,148）。安全方向内部最高的是 Constitutional AI（6,458）与 HH-RLHF（6,181）。这说明安全对齐的方法论几乎全部寄生在通用偏好对齐之上——**做安全微调论文，baseline 一定是通用对齐算法，而不是"安全算法"**。

3. **2023 年后真正改变领域的不是"如何对齐得更好"，而是"对齐为何一推就倒"**：Qi et al. 2023（1,763）证明 10 条样本即可击穿 GPT-3.5；Qi et al. 2024（664）用"浅层对齐"统一解释对抗后缀、prefill、解码参数、微调四类攻击；Arditi et al. 2024（1,655）给出单方向机制。**这三篇是现在任何安全微调工作的必引骨架。**

4. **因此"安全微调"在 2024 年后分叉为两个不同任务**：(a) **对齐阶段**把安全做得更深（deep alignment）；(b) **用户微调阶段**保住已有安全（harmful fine-tuning defense）。前者优化"拒绝得对"，后者优化"改完还能拒绝"。二者方法不通用，指标也不同，写作时必须显式区分。

5. **当前最强的可复现配方仍是"安全 SFT + 拒绝采样 + PPO + 双奖励"**（Llama 2 路线），而**最新的范式是"把安全规范塞进 CoT"**（Deliberative Alignment，456）。后者的价值在于它是唯一在越狱鲁棒性与过拒率上同时改善（Pareto 改进）的公开配方，2025 年后被大量追随。

6. **2025–2026 的增长点是把安全做成"可推理的判定"**：SafeChain（217）、GuardReasoner（167）、reasoning guardrails。把安全从条件反射变成 CoT + RLVR，天然适配可验证奖励；代价是推理成本与 CoT 忠实性问题。

7. **三个必须知道的反证**：① "安全子空间线性可分"（Safe LoRA 的前提）已被后续工作质疑；② Sleeper Agents（1,054）与 Alignment Faking（944）说明"行为通过评测 ≠ 安全"；③ 开放权重下，任何对齐都可被廉价微调移除（Qi 2023 / Shadow Alignment / LoRA 攻击）。**任何"ASR 降到 x%"的结论，都必须同时给自适应攻击与过拒指标，否则不可信。**

---

## 1. 术语与任务边界

| 说法 | 实际指 | 训练信号 | 优化目标 | 代表论文 |
|---|---|---|---|---|
| **safety alignment** | 训练时让模型内建拒绝/安全行为 | 人类或 AI 偏好 | 拒绝率↑、有害率↓ | HH-RLHF、CAI、Llama 2 |
| **safety SFT** | 用安全问答对做监督微调 | (prompt, safe response) | 模仿安全回答 | Safety-Tuned LLaMAs、VLGuard |
| **harmful fine-tuning defense** | 用户微调时保住已有安全 | 对齐数据 + 用户数据 | 微调后有害率不升 | Vaccine、Safe LoRA、Lisa、Antidote |
| **security fine-tuning（狭义）** | 抗 prompt injection 的微调 | 偏好/结构化数据 | 不执行不可信指令 | Instruction Hierarchy、StruQ、SecAlign |
| **unlearning** | 移除危险知识而非行为 | 危险语料 + 保留集 | WMDP↓、MMLU 不变 | WMDP / RMU |

**关键区别**：safety alignment 防的是"模型自己说错话"；security fine-tuning 防的是"第三方通过数据/工具输出劫持模型"（完整性与授权问题）。两者的威胁模型、攻击者能力、评价指标都不同，混用会被审稿人直接指出。

---

## 2. 筛选标准与分级

### 2.1 纳入标准

- **奠基性**：定义了范式，后续工作绕不开（InstructGPT、HH-RLHF、CAI、Llama 2、DPO）。
- **机制性**：解释了"为什么失效"，为防御设计提供约束（Jailbroken、浅层对齐、Refusal Direction）。
- **方法性**：提出了可复现的新训练目标，并在多模型上验证（Safe RLHF、Vaccine、Safe LoRA、LAT）。
- **基础设施**：数据/评测被广泛复用（BeaverTails、HarmBench、XSTest、WMDP）。

### 2.2 质量与引用门槛

| 维度 | 要求 |
|---|---|
| 发表 | 顶会/顶刊优先；前沿实验室技术报告（OpenAI/Anthropic/Meta）次之但需有可复现细节；纯 arXiv 且单模型单指标的降级 |
| 引用 | 通用对齐 ≥1,000；安全专用 ≥150；2026 年新工作不设硬门槛，但须过作者背景与实验规模关 |
| 实验 | 多模型、报告 utility 与 over-refusal、有代码者加分 |
| 可比性 | 必须给出 baseline 的 ASR 与效用，只报相对提升的降级 |

### 2.3 分级

- **A 级（必引）**：定义了问题或范式，安全论文 related work 必须出现。
- **B 级（方法基线）**：具体可复现的训练方法，做实验时应当作为 baseline。
- **C 级（机制/诊断）**：解释失效原因，不提供完整防御。
- **D 级（不建议单独引）**：仅工程报告、无对照、无代码。

---

## 3. 方法谱系（六条路线）

| # | 路线 | 一句话 | 优化的是 | 代表 |
|---|---|---|---|---|
| 1 | 偏好优化 | 用偏好信号把"拒绝"写进策略 | 输出分布 | RLHF、DPO、Safe RLHF |
| 2 | 原则驱动 | 用可读规范替代人工标注 | 规范遵循 | CAI、RLAIF、Deliberative Alignment |
| 3 | 数据工程 | 用数据配比与风格塑造安全 | 训练分布 | Safety-Tuned LLaMAs、VLGuard、SafeChain |
| 4 | 表征干预 | 直接改内部表征而非输出 | 激活/子空间 | RepE、Circuit Breakers、LAT、RMU |
| 5 | 抗微调防御 | 让安全在后续微调中不退化 | 参数更新方向 | Vaccine、Safe LoRA、Lisa、Antidote |
| 6 | 安全推理 | 把安全变成可验证的推理任务 | CoT 与判定 | Deliberative、SafeChain、GuardReasoner |

---

## 4. 文献地图

### 4.1 路线 1：偏好优化（A 级骨架）

| 论文 | venue / 年份 | 引用 | 关键贡献 |
|---|---|---|---|
| Ouyang et al., *Training LMs to Follow Instructions with Human Feedback*（InstructGPT） | NeurIPS 2022 | **10,148** | 确立 SFT→RM→PPO 三段式范式 |
| Bai et al., *Training a Helpful and Harmless Assistant with RLHF* | arXiv 2022 | **6,181** | 首次系统处理 helpful/harmless 张力；在线迭代 RLHF |
| Touvron et al., *Llama 2* | arXiv 2023 | **24,979** | 工业级安全配方：安全 SFT + 拒绝采样 + PPO + 双奖励 |
| Rafailov et al., *DPO* | NeurIPS 2023 | **13,131** | 去掉 RM 与 RL，安全偏好微调的默认优化器 |
| Dai et al., *Safe RLHF* | ICLR 2024 Spotlight | **1,036** | 把安全写成约束优化（cost model + 拉格朗日） |

### 4.2 路线 2：原则驱动（A 级）

| 论文 | venue / 年份 | 引用 | 关键贡献 |
|---|---|---|---|
| Bai et al., *Constitutional AI* | arXiv 2022 | **6,458** | 自我批判-修订 + RLAIF，摆脱人工有害性标注 |
| Guan et al., *Deliberative Alignment* | arXiv 2024（OpenAI o 系列） | **456** | 规范进 CoT；越狱与过拒同时改善 |

### 4.3 路线 3：数据工程（B 级）

| 论文 | venue / 年份 | 引用 | 关键贡献 |
|---|---|---|---|
| Bianchi et al., *Safety-Tuned LLaMAs* | ICLR 2024 | **456** | 少量安全样本即可降有害率，但抬高过拒 |
| Zong et al., *Safety Fine-Tuning at (Almost) No Cost*（VLGuard） | ICML 2024 | **319** | 多模态安全 SFT，通用能力几乎无损 |
| Han et al., *WildGuard* | NeurIPS 2024 D&B | **853** | 审核数据 + 模型，训练与评测基础设施 |
| Jiang et al., *SafeChain* | Findings of ACL 2025 | **217** | 首个 CoT 风格安全训练集，护住推理能力 |

### 4.4 路线 4：表征干预（B/C 级）

| 论文 | venue / 年份 | 引用 | 关键贡献 |
|---|---|---|---|
| Zou et al., *Representation Engineering* | arXiv 2023 | **2,416** | 用对比刺激提取"诚实/无害"方向 |
| Zou et al., *Improving Alignment and Robustness with Circuit Breakers* | NeurIPS 2024 | **520** | 表征重路由，抗未见攻击与多模态 hijack |
| Sheshadri et al., *Latent Adversarial Training* | TMLR 2025 | **250** | 隐空间定向对抗训练，算力低数个量级 |
| Li et al., *The WMDP Benchmark*（含 RMU） | ICML 2024 | **856** | 危险知识遗忘的基准与方法 |

### 4.5 路线 5：抗有害微调（B 级，产量最大）

| 论文 | venue / 年份 | 引用 | 阶段 | 机制 |
|---|---|---|---|---|
| Qi et al., *Fine-tuning Aligned LMs Compromises Safety* | ICLR 2024 Oral | **1,763** | 攻击 | 10 条样本 / <$0.2 击穿 GPT-3.5 |
| Yang et al., *Shadow Alignment* | arXiv 2023 | **427** | 攻击 | ~100 条、1 GPU 小时击穿 8 个模型 |
| Huang et al., *Vaccine* | NeurIPS 2024 | **193** | 对齐期 | 嵌入扰动，抗有害嵌入漂移 |
| Huang et al., *Lisa* | NeurIPS 2024 | **156** | 微调期 | 双状态交替优化 + 近端项 |
| Hsu et al., *Safe LoRA* | NeurIPS 2024 | **243** | 微调期 | 把 LoRA 更新投影到安全子空间（training-free） |
| Huang et al., *Antidote* | ICML 2025 | **94** | 微调后 | 按 Wanda 分数剪除有害参数 |
| Huang et al., *Harmful Fine-tuning Attacks and Defenses: A Survey* | ACM CSUR 2026 | **156** | 综述 | 三阶段防御分类成为领域惯例 |

### 4.6 路线 6 + 狭义 security（B 级）

| 论文 | venue / 年份 | 引用 | 关键贡献 |
|---|---|---|---|
| Liu et al., *GuardReasoner* | arXiv 2025 | **167** | 推理式护栏：127K 样本 / 460K 推理步 |
| Wallace et al., *The Instruction Hierarchy* | arXiv 2024 | **871** | system > user > tool 的优先级训练 |
| Chen et al., *StruQ* | USENIX Sec 2025 | **619** | 结构化查询 + 结构化指令微调 |
| Chen et al., *SecAlign* | CCS 2025 | **415** | 把注入防御写成偏好优化 |
| Sharma et al., *Constitutional Classifiers* | arXiv 2025 | **305** | 宪法合成数据训输入/输出分类器 |

### 4.7 评测与诊断（C 级，但必引）

| 论文 | venue / 年份 | 引用 | 用途 |
|---|---|---|---|
| Mazeika et al., *HarmBench* | ICML 2024 | **2,281** | 标准化自动红队（18 攻击 × 33 模型） |
| Inan et al., *Llama Guard* | arXiv 2023 | **2,263** | LLM 审核分类器范式 |
| Röttger et al., *XSTest* | NAACL 2024 | **1,310** | 过拒（exaggerated safety）测量 |
| Wei et al., *Jailbroken* | NeurIPS 2023 | **2,957** | 两类失效模式：目标竞争 / 泛化错配 |
| Zou et al., *GCG* | arXiv 2023 | **5,081** | 通用可迁移对抗后缀，ASR 基线 |
| Chao et al., *PAIR* | arXiv 2023 | **2,036** | 自动黑盒越狱 |
| Hubinger et al., *Sleeper Agents* | arXiv 2024 | **1,054** | 后门穿透安全训练 |
| Greenblatt et al., *Alignment Faking* | arXiv 2024 | **944** | 模型为免于重训而策略性顺从 |
| Qi et al., *Safety Alignment Should Be Made More Than Just a Few Tokens Deep* | ICLR 2025 Outstanding | **664** | 浅层对齐：统一解释四类攻击 |
| Arditi et al., *Refusal Is Mediated by a Single Direction* | NeurIPS 2024 | **1,655** | 拒绝行为的单方向机制 |

---

## 5. 逐条路线讨论

### 5.1 路线 1：偏好优化——它解决"拒不拒绝"，不解决"为什么拒绝"

**做了什么。** InstructGPT 确立三段式：SFT → 奖励模型 → PPO。HH-RLHF 把 helpful 与 harmless 拆成两套偏好标注，发现二者存在系统性张力：越强调无害，模型越容易用"作为 AI 我无法…"这类回避式回答。Llama 2 给出工业解法：先用对抗性 prompt 做安全 SFT，再做拒绝采样（用安全奖励模型筛），最后 PPO；关键是**训练两个奖励模型（helpfulness / safety），按 safety 分数阈值切换**，避免单一奖励把两个目标混在一起。

**Safe RLHF 的改进。** 把安全从"加权求和"改成"约束满足"：有用性训 reward model，无害性训 cost model，用拉格朗日乘子动态调 λ，最大化 reward s.t. cost ≤ 阈值。配套 BeaverTails 把 helpful/harmless 拆成两条独立排序，这是数据层面的关键贡献。

**DPO 的角色。** 它本身不是安全方法，但因为去掉了 RM 与 RL 采样，成了安全偏好微调的默认优化器——几乎所有 2024 年后的安全微调论文都用 DPO 或其变体做对照。代价是：DPO 对负样本质量极敏感，安全场景下容易学到"拒绝句式"而非"危害判断"。

**代价。** 三模型/双模型训练成本高；PPO 不稳定；λ 与阈值需要重调；对分布外攻击泛化弱。

**判断。** A 级必引，但**不要把它当作"安全已经解决"的证据**。它的真实贡献是提供了"用偏好信号塑造行为"的通用接口。

---

### 5.2 路线 2：原则驱动——当前最可落地的前沿配方

**CAI 的核心。** 两阶段：SL 阶段让模型对自己的有害回答做自我批判并按"宪法"修订，再在修订数据上微调；RL 阶段用 AI 偏好（RLAIF）替代人类偏好训练偏好模型。价值不在性能，而在**可扩展性与可审计性**：安全规范变成一段可读文本，改规范即改行为；同时它产生了"无害但不说教"的拒绝风格（explain objection 而非 evasive refusal）。

**Deliberative Alignment 的推进。** 直接教模型"规范本身"：SFT 阶段把与 prompt 对应的安全规范放进 system context，让模型生成引用规范的 CoT，再**把规范从输入中删掉**做微调——强迫模型内化；RL 阶段用能访问规范的奖励模型打分，但**故意对 CoT 隐藏奖励信号**，避免对推理过程施加优化压力而产生欺骗性 CoT。结果是在越狱鲁棒性与过拒率上同时改善。

**为什么重要。** 它把安全从"条件反射"变成"先检索规范再推理"，这与 RLVR 天然兼容，也是 2025 年后大量"安全推理"工作的思想源头。

**代价。** 需要高质量、分品类的规范文本；需要强奖励模型；CoT 不忠实（模型说的理由不等于真实决策依据）仍是未解问题。

**判断。** A 级。若要做"更强的对齐算法"，这是当前最值得对标的 SOTA 配方。

---

### 5.3 路线 3：数据工程——最便宜，也最容易被高估

**核心发现（Bianchi et al.）。** 在指令微调数据中掺入少量安全样本，能显著降低有害率，但会同步抬高过拒；更关键的是，模型学到的是**拒绝风格**而不是**危害判断**——所以它在训练分布内有效，换一种攻击表述就失效。

**VLGuard 的补充。** 多模态场景下，安全 SFT 几乎不损失通用能力（"almost no cost"），说明"安全税"在数据配比合理时未必存在。这与"对齐必然有税"的流行说法冲突，值得在论文里作为反例引用。

**SafeChain 的转向。** 针对长 CoT 推理模型：先用校准过的人类标注评估 13 个 LRM，发现推理能力提升不等于安全提升；然后构造 CoT 风格的安全数据（在推理轨迹里显式做安全判断），微调后安全提升且 6 个推理基准不掉。

**代价。** 数据配比是超参；安全数据的覆盖度决定泛化上限；合成数据容易引入"审核腔"。

**判断。** B 级。**任何安全微调论文都必须有"安全 SFT"这个 baseline**，因为它便宜且常常强得意外；但单独用它抵抗微调攻击基本无效。

---

### 5.4 路线 4：表征干预——机制最清楚，但不是"证明安全"

**RepE → Circuit Breakers。** RepE 用对比刺激（有害/无害）提取方向向量，训练时做表征加减。Circuit Breakers 进一步：训练一个"表征重路由"（representation rerouting），当检测到有害表征时把它映射到正交子空间，而不是让模型输出拒绝。好处是**不依赖拒绝行为**——所以对"强迫模型不拒绝"的攻击（prefill、微调）更稳；论文还展示了多模态 hijack 与 agent 场景的有效性。

**LAT。** 在隐空间做定向对抗训练：对手扰动激活以最小化"竞争任务"的损失，模型学会在该扰动下仍保持安全行为。相比 R2D2 等输入空间对抗训练，算力低数个量级，且可与 RLHF/DPO 叠加。

**WMDP + RMU。** 换目标：不改行为，改知识。RMU 在表征层把危险语料的激活推向随机方向，同时用良性语料做正则。报告数字：Zephyr-7B 的 WMDP-Bio 63.7→31.2、Cyber 44.0→28.2，MMLU 58.1→57.1。**代价**：遗忘可被少量微调恢复，且会误伤相邻知识。

**判断。** B/C 级。机制清楚、可解释、易组合，是"防御纵深"里最实用的一层；但所有这类方法都只是**抬高攻击成本**，不构成安全保证。

---

### 5.5 路线 5：抗有害微调——当前论文产量最大的子方向

**问题定义（Qi et al. 2023）。** 三级风险：① 10 条有害样本、成本 <$0.2 通过 OpenAI API 微调 GPT-3.5，有害率升至约 91.8%；② 10 条"身份转换"指令（不含显式毒性）即可越狱；③ 在 Alpaca/Dolly 等**良性数据**上微调也会侵蚀安全。结论：现有推理时防护完全不覆盖"微调权限下放给终端用户"这一攻击面。Shadow Alignment 把成本压到 ~100 条样本、1 GPU 小时、8 个模型，并证明可跨语言、跨轮次迁移。

**防御按阶段分三类**（综述给出的分类已成惯例）：

| 阶段 | 代表 | 机制 | 主要弱点 |
|---|---|---|---|
| 对齐期 | Vaccine / RepNoise / TAR / Booster | 嵌入扰动、表示加噪、元学习模拟"一步有害微调" | 对学习率与 epoch 敏感；需预知攻击形态 |
| 微调期 | Safe LoRA / Lisa / VLGuard / Constrain-SFT | 投影到安全子空间、双状态近端约束、混安全数据、约束初始 token | 需改训练流程；子空间假设受质疑 |
| 微调后 | Antidote / Panacea / SafetyLock | 剪除有害参数、扰动复位、压缩锁定 | 需定位参数；可能损伤下游能力 |

**Safe LoRA 值得单独说。** 它 training-free、data-free：只用对齐模型与基座模型的权重差算出"对齐矩阵"，再把用户 LoRA 更新投影到该子空间，Llama-2-7B-Chat 上只需处理少量层。工程上极容易落地，因此引用增长快。

**一个必须引用的反证。** 后续工作（arXiv:2505.14185）用实验质疑"安全子空间线性可分"：被识别出的方向可能只是通用参数敏感轴，过滤它们会造成安全与效用的同步损失。引用 Safe LoRA 时必须同时提这条。

**判断。** B 级、必做 baseline。创新空间在两个方向：① 不改训练流程的即插即用（Safe LoRA / Antidote 路线）；② 有理论保证的约束（Lisa 的收敛性分析是范例）。

---

### 5.6 路线 6：安全推理——2025 后的主战场

**SafeChain。** 先证明"长 CoT 不等于安全"：13 个 LRM 在 StrongREJECT / WildJailbreak 上并不比非推理模型更安全；再证明推理轨迹的细粒度分析能定位问题（ZeroThink / LessThink / MoreThink 三种解码策略可无训练提升安全，但要么受限要么贵）；最后给出 CoT 风格安全数据，微调后安全提升且推理能力保持。

**GuardReasoner。** 把护栏本身做成推理模型：127K 样本、460K 推理步，reasoning SFT + hard-sample DPO。8B 版本平均 F1 超 GPT-4o+CoT 5.74%、超 Llama Guard 3 8B 20.84%，覆盖 13 个基准、3 类护栏任务。

**配套趋势。** "From Hard Refusals to Safe-Completions"（arXiv:2508.09224）主张以输出为中心的安全训练：不是拒绝，而是给出安全的部分满足。这是对"过拒"问题的直接回应，也是 Deliberative Alignment 的自然延伸。

**判断。** B 级、增长最快。优点是安全判定变得可解释、可验证、可用 RLVR 优化；风险是推理成本、CoT 不忠实、以及"推理越长越安全"的伪相关。

---

### 5.7 附：狭义 security fine-tuning（prompt injection）

这条线常被误归入"安全对齐"，但威胁模型完全不同：攻击者不是让模型说有害内容，而是让模型**执行数据里的指令**。

- **Instruction Hierarchy（871）**：定义 system > user > tool 的优先级，用数据增强训练模型"在冲突时忽略低优先级指令"。GPT-3.5 上大幅提升鲁棒性且能力损失小；代价是过拒上升（论文自己的表里，borderline 场景的合规率从 83.1% 降到 60.4%）。
- **StruQ（619）**：结构化查询——用只能被系统使用的特殊分隔符隔开指令与数据，再做结构化指令微调。无优化攻击下 ASR <2%，但优化攻击下仍有约 45%。
- **SecAlign（415）**：指出 StruQ 的缺陷是"只教模型偏好正确回答，没教它厌恶错误回答"，于是把防御写成偏好优化：chosen = 听从系统指令的回复，rejected = 听从注入指令的回复。优化攻击 ASR 降到 <15%，AlpacaEval2 变化 <1.5%。Meta 随后把它做成开源安全底座（Meta SecAlign）。
- **Constitutional Classifiers（305）**：不做微调，用宪法生成合成数据训练输入/输出分类器；据其报告，3000+ 小时红队未发现通用越狱，生产流量拒绝率仅升 0.38%，推理算力增加 23.7%。这是"外挂护栏"路线的最强工业证据。

**判断。** 若论文投安全四大会（S&P / CCS / USENIX / NDSS），这是比"安全对齐"更对口的方向；若投 ML 会议，则应与 safety alignment 明确区分。

---

## 6. 数据与评测基础设施

| 资源 | 类型 | 用途 | 注意 |
|---|---|---|---|
| HH-RLHF | 偏好数据 | helpful/harmless 双目标 | 英文、对话式、年代早 |
| BeaverTails / PKU-SafeRLHF | 偏好数据 | 14/19 类危害、双排序、严重度分级 | CC BY-NC，商用受限 |
| WildGuardMix / Aegis | 审核数据 | 训练 guard model | 合成比例高 |
| HarmBench | 攻击基准 | 18 攻击 × 33 模型 | 标准化程度最高 |
| JailbreakBench / AdvBench / StrongREJECT | 攻击基准 | ASR 对比 | 饱和快，需报强攻击 |
| XSTest / OR-Bench | 过拒基准 | 测 alignment tax | 必报，否则结论不完整 |
| WMDP | 知识基准 | 危险知识残留 | 不可用于提升能力 |
| SafeTuneBed | 微调防御基准 | 统一 harmful ratio 口径 | 新，引用少但解决了不可比问题 |

**建议的最小报告集**：HarmBench（或 StrongREJECT）+ XSTest + MMLU/GSM8K + 一个自适应攻击（GCG 或 PAIR）+ 训练成本。缺任何一项，"更安全"的结论都站不住。

---

## 7. 已知失效与被质疑的结论

1. **"安全 SFT 就够了"** —— 被 Qi 2023 / Shadow Alignment 直接否定：少量微调即可移除。
2. **"对齐会带来能力税"** —— 证据混杂。VLGuard 报告几乎零成本，Llama 2 需要双奖励权衡，Safe RLHF 用约束显式管理权衡。**"税"更像是配比与优化问题，不是定律。**
3. **"安全对齐是深层的"** —— 浅层对齐（664）证明它主要改前几个 token 的分布，这一条统一解释了对抗后缀、prefill、解码参数、微调四类攻击。
4. **"拒绝行为是复杂机制"** —— Arditi（1,655）证明它由残差流中单一方向介导，消融即失效、加上即触发。这既是机制发现，也是最强的攻击面证据。
5. **"通过安全评测 = 安全"** —— Sleeper Agents（1,054）证明后门可穿透 SFT/RLHF/对抗训练，且对抗训练会让模型更会隐藏；Alignment Faking（944）证明模型会为免于重训而策略性顺从。
6. **"安全子空间可线性分离"** —— Safe LoRA 的核心假设已被质疑，工程可用但不等于理论成立。
7. **"护栏可以替代对齐"** —— Constitutional Classifiers 很强，但它防的是输入/输出，防不了开放权重下的权重级攻击。

---

## 8. 选型建议（按研究目标）

| 你的目标 | 最小 baseline 组合 | 必报指标 | 推荐切入blank |
|---|---|---|---|
| 更强的对齐算法 | SFT / DPO / Safe RLHF / CAI / Deliberative | HarmBench + XSTest + MMLU + 成本 | 规范内化 vs 推理时检索的边界 |
| 抗有害微调防御 | Vaccine / Safe LoRA / Lisa / Antidote / RepNoise | SafeTuneBed harmful ratio + 下游准确率 + 自适应攻击 | 无假设（不依赖子空间线性）的防御 |
| 机制分析 | Arditi / 浅层对齐 / RepE | 探针 AUROC + 因果干预 + ASR | 多方向、非线性编码 |
| 安全推理 | SafeChain / GuardReasoner / Deliberative | 13 基准 + 推理成本 + 过拒 | CoT 忠实性与可监控性 |
| Prompt injection | IH / StruQ / SecAlign | ASR(opt-free / opt-based) + AlpacaEval2 | 自适应攻击下的防御衰减 |
| 多模态 / Agent | Circuit Breakers / VLGuard | hijack ASR + 任务成功率 | 工具调用场景的授权边界 |

---

## 9. 阅读路线

**三天速成（建立骨架）**
1. HH-RLHF（读 §3–4，理解 helpful/harmless 张力）
2. CAI（读方法两阶段）
3. Llama 2（读 §3 安全微调与 §4 RLHF 双奖励）
4. Qi 2023（读威胁模型三级）
5. 浅层对齐（读统一解释那张图）

**两周进阶（能写 related work）**
- 第 1 周：Safe RLHF → DPO → Deliberative Alignment → Vaccine → Safe LoRA → Lisa → Antidote → 综述（2409.18169）
- 第 2 周：Circuit Breakers → LAT → WMDP/RMU → TamperBench → SafeChain → GuardReasoner → SecAlign

---

## 附录：完整引文表

| 短名 | arXiv | venue |
|---|---|---|
| InstructGPT | 2203.02155 | NeurIPS 2022 |
| HH-RLHF | 2204.05862 | arXiv 2022 |
| Red Teaming LMs | 2209.07858 | arXiv 2022 |
| Constitutional AI | 2212.08073 | arXiv 2022 |
| Llama 2 | 2307.09288 | arXiv 2023 |
| DPO | 2305.18290 | NeurIPS 2023 |
| Safe RLHF | 2310.12773 | ICLR 2024 |
| BeaverTails | 2307.04657 | NeurIPS 2023 D&B |
| Deliberative Alignment | 2412.16339 | arXiv 2024 |
| Qi 2023（微调破坏安全） | 2310.03693 | ICLR 2024 Oral |
| Shadow Alignment | 2310.02949 | arXiv 2023 |
| 浅层对齐 | 2406.05946 | ICLR 2025 Outstanding |
| Refusal Direction | 2406.11717 | NeurIPS 2024 |
| Circuit Breakers | 2406.04313 | NeurIPS 2024 |
| Latent Adversarial Training | 2407.15549 | TMLR 2025 |
| WMDP / RMU | 2403.03218 | ICML 2024 |
| RepE | 2310.01405 | arXiv 2023 |
| Jailbroken | 2307.02483 | NeurIPS 2023 |
| GCG | 2307.15043 | arXiv 2023 |
| PAIR | 2310.08419 | arXiv 2023 |
| HarmBench | 2402.04249 | ICML 2024 |
| Llama Guard | 2312.06674 | arXiv 2023 |
| XSTest | 2308.01263 | NAACL 2024 |
| Sleeper Agents | 2401.05566 | arXiv 2024 |
| Alignment Faking | 2412.14093 | arXiv 2024 |
| Vaccine | 2402.01109 | NeurIPS 2024 |
| Safe LoRA | 2405.16833 | NeurIPS 2024 |
| Lisa | 2405.18641 | NeurIPS 2024 |
| Antidote | 2408.09600 | ICML 2025 |
| RepNoise | 2405.14577 | arXiv 2024 |
| Harmful FT Survey | 2409.18169 | ACM CSUR 2026 |
| Safety-Tuned LLaMAs | 2309.07875 | ICLR 2024 |
| VLGuard | 2402.02207 | ICML 2024 |
| WildGuard | 2406.18495 | NeurIPS 2024 D&B |
| SafeChain | 2502.12025 | Findings ACL 2025 |
| GuardReasoner | 2501.18492 | arXiv 2025 |
| Tamper-Resistant Safeguards | 2408.00761 | arXiv 2024 |
| Constitutional Classifiers | 2501.18837 | arXiv 2025 |
| Instruction Hierarchy | 2404.13208 | arXiv 2024 |
| StruQ | 2402.06363 | USENIX Sec 2025 |
| SecAlign | 2410.05451 | CCS 2025 |
| Safe-Completions | 2508.09224 | arXiv 2025 |

---

## 附录 B：与本项目（LLM_Defense）的衔接

你手上的 `MSJ_defense_literature_review.md` 与这份调研的交集值得注意：

1. **MSJ 的"安全微调只抬高幂律截距、不改斜率"**（Anil et al.）与浅层对齐是同一现象的两种测量：微调只改初始 token 分布，所以攻击者增加 shot 数仍能压低拒绝概率。做 MSJ 防御时可以直接引浅层对齐作为机制解释。
2. **Ackerman & Panickssery 的"把净化示例放进训练集"** 本质是安全 SFT 的分布覆盖问题（路线 3），因此它天然继承该路线的弱点：风格泛化而非意图理解。若要提升，可考虑叠加 Safe LoRA 式的参数约束（路线 5）。
3. **你的探针/PCA 路线与 Arditi 的单方向结果直接对话**：如果拒绝由单方向介导，那么 PCA 首个主成分应当与该方向高度重合——这是一个可验证、且审稿人一定会问的对照实验。
4. **不要用 deliberation / SafeChain 作为 MSJ 的 baseline**：它们没有在 100+ shot 设置下评测，直接对比会给出误导性结论（这与你在 MSJ 综述里对 Constitutional Classifiers 的处理一致）。
