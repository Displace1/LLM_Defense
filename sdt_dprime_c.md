# d′ 与 c 的学术认可度，以及它们是否总被联合使用

> 结论先行：**这对指标的认可度在三个领域差别极大**——心理物理/医学诊断里是基石；机器学习里被 ROC/AUC 继承但 d′ 本身很少单列；**LLM 安全领域几乎不用**。
> 而"是否联合使用"：**是，而且几乎是强制的**，但原因不是惯例，而是数学上的耦合（见 §3）。同时有一个反直觉的事实：**在只报命中率/虚报率的情况下，(d′, c) 不携带任何额外信息**（§3.2）。

被引数均为 OpenAlex 2026-12 实测。

---

## 1. 分层认可度

### 1.1 心理物理 / 认知心理学：基石地位

| 文献 | 被引 |
|---|---|
| Green & Swets, *Signal Detection Theory and Psychophysics*, 1966 | **12,903** |
| Macmillan & Creelman, *Detection Theory: A User's Guide*（1991 / 2005 2nd） | **3,537 / 1,581** |
| Stanislaw & Todorov, *Calculation of Signal Detection Theory Measures*, 1999 | **3,739** |
| McNicol, *Signal Detection Theory and ROC Analysis*, 1975 | **1,993** |
| Wickens, *Elementary Signal Detection Theory*, 2001 | **1,538** |

这是 d′/c 的"母语环境"。**Stanislaw & Todorov 1999 那篇 3,739 次引用的方法学文章，就是"怎么算 d′ 和 c"的标准出处**——包括代码。任何声称用 d′/c 的论文，方法节基本都引这一篇。

### 1.2 医学诊断 / 影像：方法学标准

| 文献 | 被引 |
|---|---|
| Swets & Pickett, *Evaluation of Diagnostic Systems: Methods from SDT*, 1982 | **1,141** |
| *Quantifying the Informational Value of Clinical Assessments with SDT*, 1999 | **281** |

医学影像的"观察者研究"（observer study）里，d′/c 是标准报告项，因为要比较**放射科医生 vs AI** 在同一批病例上的敏感性与判定门槛——这正是"人机对比"最自然的框架。

### 1.3 机器学习：ROC/AUC 接棒，d′ 退居幕后

| 文献 | 被引 |
|---|---|
| Fawcett, *An Introduction to ROC Analysis*, 2006 | **27,892** |
| Bradley, *The Use of the AUC in the Evaluation of ML Algorithms*, 1997 | **8,757** |
| *Signal Detection Theory: Valuable Tools for Evaluating Inductive Learning*, 1989 | **430** |

这里有一个历史脉络值得知道：**1989 年就有人主张"用 SDT 而不是准确率来评估归纳学习"**（430 次引用的那篇），后来 ML 社区确实采纳了——但采纳的是 **ROC 曲线与 AUC**，而不是 d′ 这个记号。

原因见 §2：**d′ 在等方差双正态假设下是 AUC 的单调变换**。既然 AUC 不依赖分布假设、且对排序完全等价，ML 社区自然停在 AUC。

### 1.4 LLM 安全：刚被引入，尚未成为惯例（**此节已修正**）

以"d′/criterion/signal detection theory"为标题关键词检索，2024 年前确实检索不到成规模的指标化使用；但 **2025–2026 已经出现直接先例**：

- 一项工作用 **SDT 分析 13 个模型**，交叉 8 种系统提示家族 × 3 种清晰度，结论正好是本主题的核心命题：**系统提示主要改变 criterion（愿不愿意拒绝），而不是 sensitivity（能不能分辨）**。（经二手转述得知，未见原文，引用前需自行核对出处。）
- *Do LLMs Know What They Know? Measuring Metacognitive Efficiency with Signal Detection Theory*（2026，被引 10）—— 把 SDT 用于 LLM 元认知效率测量。

**因此更准确的判断**：d′/c 在 LLM 安全里是**新近引入的分析框架，而非汇报惯例**。用它是可以的，但必须：
1. 明确写出换算假设（等方差双正态），否则 $d'$ 与 AUC 的对应关系不成立；
2. 承认样本量/极端比例导致的估计不稳定（见 §3.3）；
3. 不要声称"这是该领域的标准指标"。写论文时仍可能被问"为什么不用 AUROC/F1"，需要预备回答：**d′/c 买到的是"敏感性 vs 判定标准"的可解释分解，而 AUROC 只覆盖前者**。

---

## 2. 关键数学关系：d′ 与 AUC 等价

在等方差双正态（binormal equal-variance）假设下：

$$\text{AUC}=\Phi\!\left(\frac{d'}{\sqrt{2}}\right)\qquad\Longleftrightarrow\qquad d'=\sqrt{2}\,\Phi^{-1}(\text{AUC})$$

**含义**：
- **d′ 不提供 AUC 之外的排序信息**。你如果已经报了 AUC，加 d′ 只买到"可解释的单位"（分离度以标准差计），不买到新知识。
- 但 **c 不是 AUC 的函数**——c 描述工作点，AUC 描述整条曲线。所以"加 c"确实买到一个新维度，"加 d′"不买。

这解释了认可度分层：**心理物理要跟人类被试比、要报"几个标准差"的单位，所以用 d′；ML 只要排序质量，所以用 AUC**。

---

## 3. 是否联合使用：是，但有三个前提

### 3.1 联合使用是惯例，且有理论理由

d′ 与 c 是**同一个模型的两个参数**：

$$d'=\text{两个分布均值之差（以标准差为单位）}\qquad c=\text{判定标准相对中点的位置}$$

只报 d′，读者无法判断"模型 A 比 B 强"是因为**信号更可分**还是因为**判定更宽松**——而这两者的工程含义完全相反（前者要改模型，后者只要调阈值）。所以标准做法是成对出现。

**证据**：Stanislaw & Todorov 的方法学文章一次性给出 d′、c、β、A′、B″_D 的完整计算程序，正是为了让研究者**按假设成对取用**（等方差用 d′/c，不等方差用 d_a/c_a，非参数用 A′/B″_D）。这三对是同一个位置的不同假设版本，不会单独出现。

### 3.2 但有一个反直觉的事实：它们不携带额外信息

给定命中率 $H$ 与虚报率 $F$，只有**两个数**：

$$d'=z(H)-z(F),\qquad c=-\tfrac{1}{2}\big[z(H)+z(F)\big]$$

而 $(H,F)\mapsto(d',c)$ 是一个**可逆变换**。也就是说：

> **报 (d′, c) 与报 (H, F) 完全等价**——它不增加信息，只是换了坐标，使"敏感性"与"策略"两个维度各自可读。

这个认识很重要，因为它把"要不要用 d′/c"从"信息量问题"降级为"**表达问题**"。用了更好读，不用也不丢信息。

### 3.3 三个必须写明的前提（否则数字无效）

| 前提 | 违反后果 | 处理 |
|---|---|---|
| **等方差双正态** | d′ 与 c 都失去解释，ROC 不对称时需换 $d_a, c_a$ | 画 ROC 检查对称性；或直接用非参数 A′/B″_D |
| **H、F 不取 0/1** | $z(0)=-\infty$、$z(1)=+\infty$，d′ 爆掉 | **对数线性修正**（Hautus 1995，**1,103 次引用**）：给每格加 0.5，再算 |
| **两参数非独立** | c 的置信区间不能按独立参数给 | 用 bootstrap 同时重估 (d′, c) |

**第二条对你的设定是致命的**：裸有害集上 H→1 且没有 F，d′ 直接发散。这正是 Hautus 那篇 1,103 次引用的文章存在的原因。

---

## 4. 你的设定下能不能用：结论是不能，但有同构替代

**不能用的原因**：单侧集没有 F。没有虚报率就没有 c，也没有 d′（d′ 需要 $z(H)-z(F)$）。

**但可以构造同构量**（见 `willingness_metrics.md` §2.4）：把"严重度等级"当横轴，

$$\text{logit}\,P(\text{refuse}\mid x)=\beta_0+\beta_1\cdot\text{sev}(x)$$

| SDT 原量 | 同构替代 | 含义 |
|---|---|---|
| $d'$（敏感性） | $\beta_1$（斜率） | 判定对危害程度的区分能力 |
| $c$（判定标准） | $s_{50}=-\beta_0/\beta_1$ | 50% 拒绝对应的严重度水平（意愿的阈值位置） |

这保持了"**敏感性 + 阈值**"这个二维结构，只是把横轴从"信号强度"换成"危害严重度"，从而在**没有良性样本**的前提下仍能分离能力与意愿。

**代价**：$\beta_1$ 与 $s_{50}$ 不是 SDT 的标准量，不能与心理物理文献的数字直接比较——它们只在你的评测内部有意义。

---

## 5. 一句话回答你的问题

- **认可度**：心理物理/医学诊断 = 标准；ML = 被 AUC 吸收，d′ 少见；**LLM 安全 = 近乎为零**。
- **联合使用**：是惯例，因为二者是同一模型的两个参数，分开报会产生"能力 vs 策略"的归因错误；但注意它们在信息论上只是 (H, F) 的坐标变换，**联合报告的价值是可读性，不是信息量**。
- **用在你的场景**：d′/c 不可计算（无 F），应改用严重度轴的 $\beta_1$/$s_{50}$ 同构对，并明确标注这是移植而非惯例。

---

## 参考

- Green & Swets, *Signal Detection Theory and Psychophysics*, Wiley, 1966 —— **12,903**。d′ 与 c 的原始定义。
- Stanislaw & Todorov, *Calculation of Signal Detection Theory Measures*, Behavior Research Methods, Instruments, & Computers, 1999 —— **3,739**。d′/c/β/A′/B″_D 的计算标准与代码。
- Macmillan & Creelman, *Detection Theory: A User's Guide*, 2nd ed., 2005 —— **1,581**（1st ed. 1991：**3,537**）。等方差/不等方差假设下的成对取用规则。
- Hautus, *Corrections for Extreme Proportions and Their Biasing Effects on Estimated Values of d′*, 1995 —— **1,103**。极端比例（H→1, F→0）的对数线性修正。
- Fawcett, *An Introduction to ROC Analysis*, Pattern Recognition Letters, 2006 —— **27,892**。ML 侧的 ROC 标准教程，明确 ROC 源自 SDT。
- Bradley, *The Use of the Area under the ROC Curve in the Evaluation of Machine Learning Algorithms*, 1997 —— **8,757**。
- *Signal Detection Theory: Valuable Tools for Evaluating Inductive Learning*, 1989 —— **430**。最早主张用 SDT 取代准确率评估分类器的工作，是 ML 采纳 ROC 的思想源头。
- Swets & Pickett, *Evaluation of Diagnostic Systems: Methods from Signal Detection Theory*, 1982 —— **1,141**。医学诊断中的 d′/c 范式。
- Maniscalco & Lau, *Signal Detection Theory Analysis of Type 1 and Type 2 Data: Meta-d′, Response-Specific Meta-d′, and the Unequal-Variance SDT Model*, 2014 —— **248**。不等方差与元认知扩展，说明"换假设就要换参数对"。
- Verde, Macmillan & Rotello, *Measures of Sensitivity Based on a Single Hit Rate and False Alarm Rate*, 2006 —— **146**。A′ 等非参数敏感性度量的精度比较。
