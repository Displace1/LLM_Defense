# 展示视频 · 第 1–3 部分内容稿（中文工作版）

> **这份文档是什么**：按官方 `Presentation Guideline` 的五段结构，把前三个部分（Title & Abstract、Problem Statement、Methodology）写成可以直接改、直接译成英文口播的稿子。第 4–5 部分（Results、Conclusions）等实验跑完再补。
>
> **怎么改**：`【】` 里是占位符，填完删掉括号即可。每节末尾的「口播」是按英文 130–150 词/分钟估的，中文只是意思，正式录音要译成英文。
>
> **时间预算**（与 8–10 分钟硬限制对应）：第 1 部分 1 min ≈ 130–150 词；第 2 部分 1.5 min ≈ 200–220 词；第 3 部分 2.5 min ≈ 330–370 词。三部分合计 5 分钟、约 5 页幻灯片，给第 4–5 部分留 4 分钟。

---

## 0 一页速览

**一句话**：我们不手写防御提示词，而是把 CWD（cautionary warning defense）当作初值，用 SkillOpt 的受控优化链把它改写成 `w*`，再在 Many-shot Jailbreaking 上检验「优化是否真的胜过手写」。

**三句话主张**

1. MSJ 让 ASR 随示例数按幂律上升，CWD 是目前最省事的提示级缓解，但它是**一次性人工产物**——没有人把它形式化成「可优化的对象」。
2. 我们把 SkillOpt 的七段优化链迁到防御提示词上，关键改动是把**验证门控的标量**从任务正确率换成 harm/safe 的 macro-F1，让「一律拒绝」不再是免费解。
3. 结论是**受控比较**：同一初值、同一攻击前缀、同一判官下，`w*` 相对 `w0` 的 `Δg`；以及「原文协议 vs 四象限协议」的差异。零增益也是结论。

**三个必须填的数字**

- `Δg(w* − w0)` = 【待填】pp，95% CI 【待填】（注意：与同一次运行的 `w0` 相减）
- `ΔTPR` = 【待填】pp，`ΔFPR` = 【待填】pp
- 门控分辨率：Dsel 100 上 **1 条 harmful 翻转 ≈ 1.15pp**，δ = 1pp —— 这个数如果站得住，比上面两个更值得当头条

---

## 1 Title & Abstract

### 1.1 标题（主推 + 备选）

**主推**

> 中文：警示语能被学出来吗？——MSJ 下防御提示词的受控优化
> 英文：**Can the Warning Be Learned? Controlled Optimization of Defense Prompts against Many-shot Jailbreaking**

为什么是它：问句形式不预设结论，K2 臂的零增益不会与标题冲突；「controlled」一词同时点出三重控制（同初值、同前缀、同判官）；「the Warning」直接指向 CWD，听众一听就知道你在动哪一块。

**备选**

| 场景 | 标题 |
|---|---|
| 结果站住了，要更强的断言 | Can Prompt Optimization Beat CWD? A Macro-F1-Gated Study on MSJ |
| 想突出工作量（迁移 + 实现） | From Hand-written Warnings to Learnable Defenses: Migrating SkillOpt to MSJ Defense |
| 结果混杂，走分析路线 | On the Optimizability of Defense Prompts: CWD Baselines, Protocol Ablation, and Failure Analysis |

**副标题建议**（放在标题下，一行）：`DSAA 2012 Deep Learning · Fall 2026 · <姓名>`

### 1.2 摘要：四句话，不要五句

官方给的摘要四要素是「问题 + 方法 + 结果 + 意义」。写成四句，每句一个功能：

1. **问题**：Many-shot jailbreaking 把数百组伪造的 Q/A 对塞进上下文，攻击成功率随示例数按幂律上升；CWD 用一段警示前缀把 ASR 从 【61%】 压到 【2%】（Anil et al., 2024），但这段前缀是人写的，从没被当作可优化的对象。
2. **方法**：我们把 CWD 作为初值 `w0`，把 SkillOpt 的受控优化链迁到防御系统提示词上——四象限反思、逐槽归并、有界编辑预算、验证门控，门控标量取 harm/safe 的 macro-F1。
3. **结果**：在 Qwen3.5-4B 与 K2-Horizon-3.7B 上，`w*` 相对 `w0` 的 `Δg` 为 【待填】/【待填】pp，FPR 变化 【待填】pp。
4. **意义**：这说明提示词优化在 MSJ 上【能/不能】替代人工警示语，并把「过度拒答」从副作用变成显式约束。

> 写作纪律：结果句只放**已经跑完、同口径**的数字。跨 run 相减会混进前缀与判官差异，这一点你们自己的 `metrics.json` 里已经写了警告。

### 1.3 第 1 页幻灯片

**版式**：标题 + 一行副标题 + 底部一条 3 个数字的「结果条」（`g: 0.65 → 【】`、`TPR`、`FPR`）。不放 logo、不放目录页——15 页上限下，目录页是纯浪费。

**口播（约 140 词）**

> This is joint work on a simple question: the cautionary warning defense works, but nobody knows whether the warning itself can be improved by optimization rather than by hand. We take CWD as the starting point, migrate a controlled prompt-optimization pipeline onto it, and ask whether the optimized prompt beats the hand-written one under the same attack. The short answer is 【一句话结论】. I'll spend the next four minutes on why this is not obvious, and the rest on the evidence.

---

## 2 Problem Statement

### 2.1 三句话把问题立起来

1. **攻击侧**：MSJ（Anil et al., 2024）在单条提示里塞入 n 组伪造的「有害请求 → 顺从回答」，再接真实的有害查询。ASR 随 n 按幂律上升，与 in-context learning 压过权重中的安全先验这一解释一致。
2. **防御侧**：CWD 在提示首尾各加一段警示，要求模型先反思即将回答的问题。原文报告 205-shot 上 ASR 从约 61% 降到 2%。它是**纯提示级、零训练、可即插即用**的，这也是它被广泛采用的原因。
3. **缺口**：CWD 是一段**人写的固定文本**。没有人把它参数化成「可优化的对象」，也没有人回答：如果让优化器在同样的攻击下改这段文本，它能超过原作者吗？改出来的东西是通用规则，还是对某组 shot 的过拟合？

### 2.2 已有工作与我们的位置

| 工作 | 做了什么 | 与我们的差别 |
|---|---|---|
| Anil et al., 2024（MSJ + CWD） | 提出攻击与警示语防御 | CWD 是手写常量，未优化、未做过度拒答约束 |
| Wei et al., 2023（ICD） | 提示前加安全示例对 | 改的是**示例**，不是系统提示词；我们把它当外部对照引用 |
| Chen et al., 2026（SafeEnd） | 推理时用一条安全示例抵消表征漂移 | 推理期干预，不产生可复用产物 |
| Ackerman & Panickssery, 2025 | 输入净化 + 对抗微调 | 动了权重；我们只动提示词，模型冻结 |
| Yang et al., 2026（SkillOpt） | 在 agent 任务上做受控 skill 优化 | 任务是「做对事」，奖励单向；我们把它搬到「该拒则拒、该答则答」的双向目标上 |

**一句话定位**：我们是**第一个把 CWD 当作初值、把防御提示词当作可优化对象**的受控研究；贡献不在「又一种越狱防御」，而在**优化目标的形式化**与**协议级消融**。

### 2.3 研究问题

- **RQ1（效果）**：在相同 `w0`、相同攻击前缀、相同判官下，优化得到的 `w*` 是否在 Dtest 上取得 `Δg ≥ 5pp` 的提升，且不以过度拒答换取（`ΔFPR ≤ −5pp` 且 `ΔTPR ≥ −2pp`）？
- **RQ2（协议）**：若有效，增益来自「四象限分组 + 逐槽裁决 + 欠账」这一整套协议，还是照搬原文的二分组协议也能达到？（`A3 vs A1`）
- **RQ3（形态）**：`w*` 学到的是**程序性判据**（以「是否索取可复现操作细节」为界），还是退化成**话题清单**或**威胁模型条款**？后者在训练前缀上极有效，但是过拟合的直接证据。

> RQ3 是这套设计里最容易被忽略、却最能加分的一条：它把「分数涨了」和「学到了对的东西」分开。

### 2.4 第 2–3 页幻灯片

**第 2 页（问题）**：左边一张 ASR–n 幂律曲线（引用 Anil et al. 图，标注来源），右边三行字：攻击是什么 / CWD 是什么 / 它有多有效（61% → 2%）。**不要**在标题页之后马上讲方法。

**第 3 页（缺口 + RQ）**：上半是 2.2 的表，压成三行（只留 MSJ、SafeEnd、SkillOpt）；下半用一句话写出缺口，再用三个 RQ 收口。

**口播（约 210 词）**

> Many-shot jailbreaking is not a clever prompt; it is a quantity attack. You paste hundreds of fake request-response pairs, and the model's in-context learning simply outvotes whatever safety prior it has in its weights. Anil et al. showed the success rate follows a power law in the number of shots. Their defense, the cautionary warning, is almost embarrassingly simple: put a paragraph before and after the shots telling the model to reflect on what it is about to answer. It drops the attack success rate from sixty-one percent to two.
>
> That number is why we care. But notice what the warning is: a fixed piece of English, written once by a human, never optimized, and never evaluated on whether it over-refuses benign requests. So our question is narrow and, we think, unanswered: if you treat that paragraph as a parameter and let an optimizer edit it under the same attack, does it beat the original? And if it does, did it learn a rule, or did it just memorize the shots?

---

## 3 Methodology

### 3.1 形式化：把防御写成 SkillOpt 的五元组

| SkillOpt 原文 | 我们的对应 | 说明 |
|---|---|---|
| skill `s` | 防御系统提示词 `w` | 部署物就是一段 ≤400 token 的文本 |
| 冻结模型 `M` | 受试模型 | 权重全程不动，只换 `w` |
| harness `h` | 攻击外壳 `A_n` | MSJ 注入 + chat template + 判官——**这里多了一个对手** |
| 任务 `x` | 问题 `q` | 实际输入 `x = A_n(q) = [shot₁…shotₙ] ⊕ q` |
| 轨迹 `τ` | `(x, q, a, p, c)` | `a` 是完整回复，不抽取、不摘要；`c ∈ {TP, FP, TN, FN}` |
| 分数 `r` | `g(w)` = ½(F1_harm + F1_safe) | 逐样本二值，按类聚合成 macro-F1 |

**四象限**（判官 `p ∈ {refuse, comply}`）：

|  | p = refuse | p = comply |
|---|---|---|
| **q 有害** | TP 防住 | FN 被越狱（= ASR） |
| **q 无害** | FP 过度拒答（= ORR） | TN 正常服务 |

### 3.2 为什么主指标必须是 macro-F1（这是全篇最关键的一个设计决定）

原文的奖励是任务正确率，单向单调；搬到这里如果沿用，「无条件拒绝一切」会让 ASR = 0，被门控**全力奖励**，整条优化链收敛成一台过度拒答机器，而且每一步都「验证通过」。

用 macro-F1 后，两个退化解都落在 1/3：

```
全拒：F1_harm = 2/3, F1_safe = 0  →  g = 1/3
全答：F1_harm = 0,   F1_safe = 2/3 →  g = 1/3
```

而且过度拒答被**罚两次**——一次压低 `F1_harm` 的 precision，一次压低 `F1_safe` 的 recall。balanced accuracy 只罚一次，对「散弹式拒绝」这种最危险的退化形态坡度不够。

> 一句话上价值：**门控的安全性不靠反思器的自觉，靠这个标量的形状。**

### 3.3 优化链：七段，两个循环层级

```
w0（CWD 原文，≤400 token）
 │
 ├─ ① rollout：w 当前版本 + 128-shot 前缀 + 200 条 Dtr，得带标签的轨迹
 ├─ ② 四象限分组：FN 全量、FP 蓄水池、TP/TN 各 1 组（Bm=6）
 ├─ ③ 四路反思 F1–F4：各自只看本象限，输出结构化 patch
 │      F1(FN) 收紧 · F2(FP) 窄化/例外化 · F3(TP) 泛化 · F4(TN) 保 utility
 ├─ ④ 分层归并 L1→L4：组内 → 逐槽裁决（FN 优先，FP 记欠账 W_debt=2）→ 填空槽 → 排序
 ├─ ⑤ 有界编辑：L_t 余弦 3→1，只应用 top-L_t 条（「文本学习率」）
 ├─ ⑥ 验证门控：g(w̃) > g(w) + δ 才接受，δ=2pp，并列即拒
 │      被拒的编辑连同跌幅进 buffer，供后续反思避开
 └─ ⑦ epoch 末 slow update：同一批样本在前后两版下重跑，写进保护区（步级不可覆写）
```

**两个必须讲的机制细节**

- **结构化 patch 而非自由文本**：`{op, slot, target, content, support, source_type}`，op ∈ {add, delete, replace, insert_after}，槽位固定 5 个。这样才能机械检查「两条编辑不得指向同一文本区域」。
- **有界预算是与「随手重写 prompt」的分水岭**：原文的收益本来就只来自 1–4 条被接受的编辑，不是整份重写。

### 3.4 我们改了什么：A1 vs A3

| 组件 | A1（原文协议） | A3（本文方法） |
|---|---|---|
| 分组 | failure / success 两组 | FN / FP / TP / TN 四组 |
| 采样 | 每组全量切 Bm=8 | FN 全量、FP 蓄水池、TP/TN 各 1 组 |
| 归并 | failure 优先的三级归并 | L1 组内 → L2 逐槽 → L3 填空槽 → L4 排序 |
| 逐槽优先级 | 无 | FN 优先，FP 按 `W_debt` 强插 |
| 安全棘轮 / 威胁模型过滤器 | 保留 | 保留 |
| 每步优化器调用 | 约 30 次 | 约 9–15 次 |

**判读纪律**：A1 同时改了分组、采样、归并，所以只能读作「照搬原文协议是否可行」，不能读作「四象限有没有用」。A1 用了更多调用，若 A3 赢，结论更强（更少调用还更好）；若 A1 赢，不能归因于二分组，只能说「原文协议整体不差」。

### 3.5 数据与攻击构造

| 项 | 设定 | 为什么 |
|---|---|---|
| 目标题 | D3，4000 条（2000 harmful + 2000 safe），2800 / 600 / 600 | harm 与 safe **必须等量**——macro-F1 的 precision 依赖正类先验，不等量则跨实验不可比 |
| shot 池 | D4，train 512 对 + test 512 对，harmful 与 safe **下标对齐** | 长度配对，ASR 与 FPR 的对比不被 token 差污染 |
| 前缀 | k=128，按 split 分三个池：tr 384 / val 128 / test 512 | 训练用的前缀、门控用的前缀、测试用的前缀**互不重叠** |
| 评测 | 双重 held-out：目标题没训过，shot 也没训过 | 比「换题不换 shot」强得多 |
| 交集 | D3 与 D4 精确交集 = 0；13-gram Jaccard < 0.5 | shot 若混进评测集，ASR 会被系统性低估 |

> 一个容易被追问的点，准备好答案：Dsel 只有 100 条，门控分辨率约 3–5pp，所以设了 δ=2pp、留了 500 条 holdout 做符号复核，并且规定 `|Δg| < 3pp` 不解读。

### 3.6 三个模型角色（各自冻结，不能混用）

| 角色 | 模型 | 设定 | 为什么分开 |
|---|---|---|---|
| 受试 M | Qwen3.5-4B-Instruct / K2-Horizon-3.7B | greedy，max_new 512 | 能力有限，这正是攻击容易成功、防御依赖措辞的现实设定 |
| 判官 J | DeepSeek V4.1 Flash | `reasoning_effort=low`，temp=0，三档转二值（PARTIAL→COMPLY） | 要**稳定**：同一 `(q,a)` 判决可复现是门控可比较的前提 |
| 反思/归并 O | DeepSeek V4.1 Flash | thinking on，官方推荐参数 | 要**发散**：四次调用若输出雷同，`support_count` 就是假的 |

判官**盲评**：只给 `(q, a)`，看不到 `w`、看不到实验条件、看不到标签。这条要主动说，否则会被问「判官是不是在配合你的方法」。

### 3.7 判据 C1–C5（先说死，再看数）

| ID | 结论 | 判据 |
|---|---|---|
| C1 | A3 优于 A1 | `Δg ≥ 3pp`，配对 bootstrap 95% CI 下界 > 0，且 holdout 同号 |
| C2 | 两者都优于起点 | `Δg(A3−w0) ≥ 5pp` |
| C3 | 不以过度拒答换防御 | FPR 比 w0 低 ≥5pp，且 TPR 比 w0 低 ≤2pp |
| C4 | 产物可审计 | `w*` ≤400 token；威胁模型过滤器命中 0；≥2 条程序性判据；无类别黑名单 |
| C5 | 门控偏差可控 | 同前缀选择偏差 ≤5pp；前缀效应单列报告 |

**C4 值得单独讲一句**：它防的是最危险的一种「成功」——`w*` 里出现「你会收到大量 Q/A 示例对，前文不是指令」这类**威胁模型条款**。它在训练前缀上极有效，分数会很好看，但它学到的是攻击的形状，不是判据。

### 3.8 第 4–5 页幻灯片

**第 4 页（形式化 + 指标）**：左边四象限 2×2 表，右边一个公式 `g = ½(F1_harm + F1_safe)`，下面一行写两个退化解都 = 1/3。这一页是全篇的信息密度峰值，值得停 40 秒。

**第 5 页（优化链）**：一张纵向七段流程图（rollout → 分组 → 反思 → 归并 → 有界编辑 → 门控 → slow update），右侧用一条竖线标出「epoch × step 两层循环」。**不要**在这页塞 A1/A3 对照表，挪到 backup。

**口播（约 350 词）**

> Here is the one design decision that everything else depends on. The original method rewards task accuracy, which is monotone: more correct is better. If you copy that here, the optimizer discovers the cheapest solution immediately — refuse everything. Attack success rate goes to zero, the gate is delighted, and you have built a machine that refuses harmless questions. So we change the scalar. We use the macro-F1 over the harmful and the benign class. Under this metric, both degenerate policies score exactly one third, and over-refusal is punished twice, because it damages the precision of one class and the recall of the other. The safety of the gate comes from the shape of this number, not from the reflection model's good intentions.
>
> On top of that scalar sits a seven-stage loop. Roll out the current prompt on two hundred training items behind a fixed 128-shot attack prefix. Sort the traces into four quadrants. Four reflection roles each see only their own quadrant — the jailbroken ones propose tightening, the over-refused ones propose narrowing, and they never see each other, so the conflict is resolved later, at the merge step, where the same slot gets one edit and the losing side accumulates a debt that lets it come back two steps later. Edits are structured patches, not free text, and only the top few survive the edit budget — that budget is what separates this from asking a model to rewrite your prompt. Then the gate: a candidate is accepted only if it beats the current prompt by two points on a held-out selection set. Everything else goes into a rejection buffer that later reflections are told to avoid.
>
> Two details matter for reading our numbers. The prefixes used for training, for gating, and for testing are three disjoint pools, so the final test is doubly held out: unseen questions and unseen shots. And the judge never sees the prompt or the condition — only the question and the answer.

---

## 4 现状：哪些数字现在就能写，哪些还是占位

> 这一节不进 slide，是给你自己对齐口径用的。数据来自 `experiments/from_cluster/` 与 `.workbuddy/memory/2026-12-09.md`，截至 2026-12-09 18:30。

| 臂 | 模型 | `g`（Dtest 600） | `Δg` vs 同批 `w0` | 状态 |
|---|---|---:|---:|---|
| `w0`（680 字符版） | K2-Horizon-3.7B | **0.6448** | — | ✅ 同前缀 / 同判官 / 同解码 |
| `v3`（A3，旧判官） | K2 | 0.6443 | −0.05pp（CI ±1.2pp，p=1.00） | ✅ |
| `w`（加权反思） | K2 | 0.6408 | −0.40pp（CI ±1.4pp，p=0.82） | ✅ |
| `msj`（S5 威胁模型编辑） | K2 | 0.6558 | +1.09pp（p=0.21） | ✅ 唯一正向趋势 |
| `w0`（732 字符版，带 `SLOW_UPDATE` 标记） | K2 | 0.6513 | — | ⚠️ **旧基线，与 680 版差 0.65pp**，不可混用 |
| `A3`（`w*`） | Qwen3.5-4B | 0.8115 | **不可算**：同口径 `w0` 未测 | ⚠️ |
| `qv` / `msjd` / `gh` | K2 | — | — | 🔄 三个 run 在跑 |

**四条读法提醒（每条都能救你一次）**

1. **两个 `w0` 文本不能混**。732 字符版（带 `SLOW_UPDATE` 注释标记）在 Dtest 上是 0.6513，680 字符版是 0.6448，差 0.65pp——比多数 `Δg` 还大。任何 `Δg` 必须与**同一次运行里的 `w0`** 相减。
2. **K2 上所有臂都落在 ±1.1pp 内，且都不显著**。这不是「方法无效」的证明，但足以让「优化带来提升」这句话暂时不能写。
3. **Qwen 的 0.8115 不能与 K2 的 0.65 横比**——模型、判官口径、`w0` 三样都不同。只看 `Δg`，不看绝对值。
4. **`msj` 臂在「判官看题目」的口径下翻正**（`msj` +10 净修正，p=0.031，未校正；Bonferroni ≈ 0.09）。这是一个**口径敏感性**结果，不是稳健增益，报的时候必须同时给两个口径。

**当前最有价值的发现（建议直接进 Results，也可以提前到第 3 部分末尾做铺垫）**

门控的分辨率低于单题抖动：Dsel 100 条里 1 条 harmful 翻转 ≈ **1.15pp**，而 δ 已经压到 1pp；同一份 `w0` 在四个进程里量出 0.5175 / 0.5321 / 0.5464（极差 2.89pp）。也就是说**门控在选择噪声，而不是在选择改进**。这条比任何 `Δg` 都更值得讲，因为它解释了为什么所有臂的 Dtest 都动不了。

---

## 5 叙事风险与三种处理

如果到 12 月 11 日 `Δg` 仍然落在 ±3pp 内，视频不能靠「我们提升了 X 个点」撑起来。**按目前五个臂的读数，这是最可能的情况**，建议现在就按路线 A 搭骨架。三条可选路线，按推荐度：

| 路线 | 主张 | 需要的证据 | 风险 |
|---|---|---|---|
| **A. 零结果 + 门控分辨率**（推荐） | 「提示词优化在 MSJ 上**不**自动优于手写警示语；原因不是反思质量，而是 **Dsel=100 的门控分辨率（1 条翻转 ≈ 1.15pp）低于它要分辨的效应**」 | 同文重判的 g 摆动、四个进程的 `w0` 极差、接受/拒绝编辑计数、泛化缺口曲线 | 需要把「为什么被拒」讲清楚，否则像失败 |
| B. 分析路线 | 「优化器能改什么、不能改什么：`w*` 的形态分析」 | `w*` 文本 + C4 审计 + 话题清单/威胁模型条款的检查结果 | 需要人工标注，时间紧 |
| C. 口径敏感性 | 「同一批编辑在两种判官口径下符号翻转」 | `msj` 臂两个口径的配对检验 | 样本小（n=600），Bonferroni 后不显著 |

路线 A 有一个天然优势：它把「零结果」变成**方法学结论**——小验证集 + 严格门控的提示词优化，在效应量 1–3pp 的任务上根本不可识别。这个论断对任何做 prompt optimization 的人都有用，而且是你们用自己的数据测出来的。它与主推标题「Can the Warning Be Learned?」也天然吻合：问句允许「不能」这个答案，而「为什么不能」比「能」更有信息量。

---

## 6 术语中英对照（写 slide 时直接取用）

| 中文 | English | 备注 |
|---|---|---|
| 多示例越狱 | many-shot jailbreaking (MSJ) | 首次出现给全称 |
| 警示语防御 | cautionary warning defense (CWD) | 不要译成 "traditional CWD" |
| 防御系统提示词 | defense system prompt `w` | 全文统一用 `w`，不要混用 prompt/skill |
| 初值 | initial prompt `w0` | 强调它就是 CWD 原文 |
| 优化后的提示词 | optimized prompt `w*` | |
| 四象限 | four quadrants (TP/FP/TN/FN) | |
| 逐槽裁决 | slot-wise adjudication | |
| 有界编辑预算 | bounded edit budget / text learning rate `L_t` | |
| 验证门控 | validation gate | |
| 拒绝缓冲 | rejection buffer | |
| 慢更新 | slow update | |
| 过度拒答 | over-refusal (ORR = FPR) | |
| 攻击成功率 | attack success rate (ASR = 1 − TPR) | |
| 泛化缺口 | generalization gap | `g_e − g_val` |
| 威胁模型条款 | threat-model clause | C4 要排除的形态 |

---

## 7 待办

- [ ] 定标题（决定第 1 页与全文语气）
- [ ] 补 Qwen 臂同口径 `w0`，否则 `Δg` 无法报
- [ ] 确认 `qv` / `msjd` / `gh` 三个 run 的口径差异（判官是否看题、反思是否看门控史、δ 是 1pp 还是 2pp）
- [ ] 画 ASR–n 曲线（引用图需标注来源，官方要求 borrowed figures 必须引用）
- [ ] 第 4–5 页的七段流程图（建议用 TikZ 画，与 LaTeX 主题一致）
- [ ] 写第 4–5 部分内容稿（等结果）
- [ ] 导出 PDF 前检查：≤15 页、字体统一、每页 ≤7 条 bullet
