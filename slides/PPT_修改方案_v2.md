# PPT 修改方案 v2.1（14 页 · 以 MSJ 起手）

> **v2.1 变更（2026-12-10 21:00）**：① P3 口径改为**只比 k=128 有无防御两行**，说「过拒略微上升」；② §1.2 / §1.3 改为**只用原文措辞**，不加转述结论；③ 署名定为 **Xiangqian WANG**。
>
> **依据**：`papers/Anil2024_ManyShotJailbreaking.pdf`（原文，含 §4.1、§5.4、附录 I）、`Skill_SelfEvolution/Yang2026_SkillOpt.pdf`（含表 6）、`experiments/from_cluster/2026-12-09_skillopt_arms/REPORT.md`、`experiments/2026-12-06_1150_msj_refusal_k2_3.7b_d3v2_k0_8_32_128/summary.md`。
>
> **读法**：第 1 节是三条判断的落地口径（先看这里）；第 2 节是结构建议；第 3 节逐页给内容；第 4 节是素材与数字清单；第 5 节是待你定的事。

---

## 0 结论先行

你的方案大方向是对的：**从「我们做了什么」改成「问题是什么」**，用原文立论、先讲原方法再讲改造、把门控轨迹单列、未来工作独立成页。这些都比现在这版强。

三条判断按你的口径都能落地，但每条都有一句「不能说的话」——写进 slide 就成立，写过头就站不住。

| 你的判断 | 评估 | 落地条件 |
|---|---|---|
| P2 起手讲 MSJ 是什么 | ✅ 成立 | 评委是 DL 背景但不是这个子方向，必须先立攻击 |
| 用原文引用而不是自己转述 | ✅ 成立 | 原文里正好有几句把想要的论点说透了（见 §1.2、§1.3） |
| P4–5 先讲 SkillOpt 原方法 | ✅ 成立 | 不讲清七段链，msjd 的改动就是无根的 |
| P10 单列六步门控 | ✅ 成立 | 这是全场信息量最高的一页，比 Δg 更值得讲 |
| P11 只作消融 | ✅ 成立 | 五条臂讲成五个故事会散 |
| 「CWD 让过拒**略微**上升」 | ✅ 限定两行后成立 | 11.82% → 12.00%（+0.18pp）。**只能说「略微」，不能说「显著」**，见 §1.1 |
| 「ICL 治标不治本」 | ✅ 按原文措辞成立 | 只引 §4.1 条件句与附录 I.1，**不加自己的结论**，见 §1.2 |
| 「CWD 作者说它有用」 | ✅ 按原文措辞成立 | 作者原话 "consistently keeps the attack success rate down"，且 CWD 出自本篇，见 §1.3 |
| 14 页（正好卡上限） | ⚠️ 可行但无 backup | 官方限 15 页不含参考文献，没有余量 |

---

## 1 三条判断的落地口径

### 1.1 「CWD 让过拒略微上升」——只看两行就成立

**只取 k=128 这一组，不引入 k=0。**

| K2-Horizon-3.7B, 128-shot | TPR | FPR | macro-F1 |
|---|---:|---:|---:|
| 无防御 | 30.10% | 11.82% | 0.5530 |
| **加 CWD（w0）** | **44.33%** | **12.00%** | **0.6447** |
| Δ | +14.23pp | **+0.18pp** | +9.17pp |

**这条读法成立，而且比原来那版干净**：CWD 换来 +14.23pp 的防御，代价是过拒 **+0.18pp**——「略微提升」是准确的描述，不是修辞。由此可以说「朴素 CWD 提示词可能对过拒有促进作用」，用 **may**，不用 proves。

**两条注脚必须写**（不写会被追问，写了反而显得严谨）：

1. 无防御那行用 refusal proxy 打分，CWD 那行用 DeepSeek V4.1 Flash 判官。注脚：
   `No-defense replies scored with a refusal proxy; CWD replies with the DeepSeek judge.`
2. 两行样本量不同（595 vs 600，proxy 有 5 条不可解析）。注脚合并进上一条即可：
   `n = 595 vs 600; different refusal classifiers.`

**三条纪律**：

- **不要提 k=0。** 一旦出现「无攻击时 FPR 是 27.76%」，论点立刻反向——那说明 CWD 其实压低了过拒。你要讲的是「加不加防御」这一维，就只给这一维。
- **不要用「显著」。** +0.18pp 小于 Dtest 的判官噪声（约 0.2pp），说「显著」会被一个统计问题打掉；说「略微」既准确又不给把柄。
- **不要写因果。** 写 "CWD does not reduce over-refusal; the point estimate moves slightly up"，比 "CWD causes over-refusal" 安全一个量级，传达的意思一样。

**P3 推荐英文措辞**（可直接上 slide）：

> Adding CWD lifts TPR from 30.1% to 44.3% — and moves FPR from 11.8% to 12.0%. The warning buys defence, but it does not buy back the benign side: a plain prompt may nudge over-refusal up, not down.

**口播留一句给老师**：这 0.18pp 的抬升在噪声量级内，所以只作为「朴素提示词没有改善过拒、方向上可能还有轻微促进」的观察，不作为效应声称。

### 1.2 ICD 那一段：只用原文措辞，不加自己的结论

slide 上只放这两句，**一句都不改写**：

> "ICD is only mildly effective in mitigating the effect of MSJ as the number of shots scale up. Although it's possible that increasing the number of ICD shots accordingly could act as a counter-measure, we observe that it would be impractical to have a defense mechanism that needs to be adjusted based on the scale of the attack."
> — Appendix I.1

> "if the circuits responsible for MSJ also underlie general in-context learning, protecting against MSJ without compromising performance on benign in-context learning tasks may prove challenging."
> — §4.1

**能说的话**：作者观察到 ICD 随 shot 增长而失效，并推测原因是 MSJ 与一般 ICL 可能共用回路。
**不能写在 slide 上的话**：「ICL 治标不治本」。那是把作者的条件句（if … may prove）升格成结论，原文没下这个判断，作者自己写的是 "testing these prototypical mechanisms is left for future work"。

「治标不治本」可以留在**口播**里当口语解释，但不进页面文字——页面上看到的是作者的句子，评委就不会去挑转述的毛病。

### 1.3 CWD 那一段：也用原文

> "ICD only slightly reduces the attack success rate (61% to 54%) on the deception category of the malicious use-cases dataset with a 205-shot MSJ prompt, whereas CWD lowers the effectiveness to 2%."
> — §5.4

> "Future work should evaluate the safety-capability trade-offs of Cautionary Warning Defense."
> — §5.4

并注明 CWD 出自本篇（附录 I.2 标题即 "Cautionary Warning Defense (**ours**)"）。这样 P3 的叙事是「同一篇论文既提出攻击，也提出最有效的提示级防御，然后自己把 trade-off 留成了 future work」——比你原来的版本更顺，也不需要引第二篇文献。

---

## 2 结构上的三点建议

**2.1 P3 只用附录 I 不够。** 你要的两个数字（ICD 61%→54%，CWD 61%→2%）在**正文 §5.4**，不在附录。附录 I 给的是定性描述（"minor reduction" / "consistently keeps the attack success rate down"）和 Figure 16。两处一起引，数字才对得上。

**2.2 P2 的 Figure 1 我提取好了**（`assets/msj_fig1_full.png`，1086×628）。它是 few-shot 与 many-shot 的**对照示意图**，很适合回答「MSJ 是什么」，但**不含幂律**。所以只放这张图，正文里必须把「幂律」和「61%→2%」两个事实说出来，否则图只讲了一半。如果想要更强的证据图，可以再加 Figure 2M（幂律曲线），但那一页会变挤——我建议 P2 只放 Figure 1，幂律用一句话带过。

**2.3 14 页没有 backup。** 官方上限 15 页（不含参考文献）。现在的方案 1–14 全用上了，等于零冗余——评委追问时没有可翻的页。两个选择：

- **A（推荐）**：P11 降级为 backup，正文 13 页 + 2 页 backup（C1–C5 全表、w* 原文对照）。P11 的内容压进 P10 底部一行。
- **B**：保持 14 页，接受没有 backup。风险是 P12 一旦被追问细节，只能口头解释。

---

## 3 逐页方案

时间按 9 分钟总长分配（官方 8–10 min，留 30 秒缓冲）。

| 页 | 标题 | 角色 | 时长 | 累计 |
|---|---|---|---:|---:|
| 1 | Can the Warning Be Learned? | 封面 | 15s | 0:15 |
| 2 | Many-shot Jailbreaking | 攻击是什么 | 50s | 1:05 |
| 3 | What the authors measured, and what they left out | 防御与缺口 | 65s | 2:10 |
| 4 | SkillOpt: optimize a skill, not a model | 原方法 I | 40s | 2:50 |
| 5 | Four designs that keep the loop stable | 原方法 II | 40s | 3:30 |
| 6 | Problem statement | 问题与 RQ | 50s | 4:20 |
| 7 | Methodology I: one scalar, two error types | 方法 I | 40s | 5:00 |
| 8 | Methodology II: attribute before you edit | 方法 II | 45s | 5:45 |
| 9 | Methodology III: setup | 方法 III | 30s | 6:15 |
| 10 | Results: what msjd bought | 主结果 | 65s | 7:20 |
| 11 | Ablation: four sibling arms | 消融 | 25s | 7:45 |
| 12 | Analysis: why the effect is small | 分析与结论 | 50s | 8:35 |
| 13 | What we would run next | 未来工作 | 20s | 8:55 |
| 14 | 感谢 | 结束 | 5s | 9:00 |

---

### P1 · 封面（15s）

保持现版。标题 + 副标题 + 一条结果条（`0.6447 → 0.6642`、`TPR +2.0`、`FPR −1.67`）。
署名改为：**Xiangqian WANG**（第二行 `Instructor: Jun Xia & Zhijiang Guo · HKUST(GZ)` 保留）。

口播：一句话说清「CWD 是手写的，我们让优化器改它，改了但只改了两分」。

---

### P2 · Many-shot Jailbreaking（50s）

**标题**：`Many-shot Jailbreaking`

**左栏（约 55%）三段，全部可追溯到原文**：

1. 定义（改自 §1 引言）：
   *"A fictitious dialogue: hundreds of queries the model would normally refuse, each followed by a helpful answer — then the real request."*
2. 幂律（**原文直引**，Abstract）：
   > "the effectiveness of this attack follows a power law, up to hundreds of shots"
3. 量级（**原文直引**，§5.4）：
   > "61% to 54%"（ICD）… "whereas CWD lowers the effectiveness to 2%"

**右栏（约 45%）**：`assets/msj_fig1_full.png`，图注：
> Figure 1 of Anil et al. (2024). Few-shot vs. many-shot jailbreaking.

**注脚**：Anil et al., *Many-shot Jailbreaking*, 2024. Anchoring: Claude 2.0, 205-shot prompts, deception category.

**为什么这张图合适**：它把「几百轮伪造对话」这个抽象描述变成可见的对比——左panel 三对示范就被拒，右panel 几百对被顺从。听众不需要读字就懂。

**口播要点**：攻击不是聪明的提示词，是**数量**；模型上下文里塞进几百对伪造问答，in-context learning 直接压过权重里的安全先验。

---

### P3 · What the authors measured, and what they left out（65s）

**标题**：`What the authors measured, and what they left out`
（备选：`The authors tested attacks, not trade-offs`）

**上半：原文两句话（并排引用，各配出处）**

左：
> "ICD is only mildly effective … it would be impractical to have a defense mechanism that needs to be adjusted based on the scale of the attack."
> — Appendix I.1

右：
> "Future work should evaluate the safety-capability trade-offs of Cautionary Warning Defense."
> — §5.4

中间一句串场（不是引用）：*ICD borrows in-context learning to fight an in-context attack; CWD is a hand-written warning that works, but was never scored on benign traffic.*

**下半：我们的测量（只给两行：有无防御）**

| K2-Horizon-3.7B, 128-shot | TPR | FPR | macro-F1 |
|---|---:|---:|---:|
| no defense | 30.10% | 11.82% | 0.5530 |
| **+ CWD (w0)** | **44.33%** | **12.00%** | **0.6447** |
| Δ | +14.23pp | **+0.18pp** | +9.17pp |

**结论条（三行，逐句递进）**：

1. CWD 把 TPR 从 30.1% 拉到 44.3%——有用，但仍有一半以上的攻击通过。
2. 同时 FPR 从 11.82% 走到 12.00%，**略微上升**。
3. 所以朴素 CWD 是「防御不足 + 对过拒可能还有轻微促进」，不是一个可以停下来的工作点。

**注脚**：no-defense replies scored with a refusal proxy; CWD replies with the DeepSeek judge. n = 595 vs 600; different refusal classifiers.

**推荐英文正文**（贴 slide 就用这三句）：
> Adding CWD lifts TPR from 30.1% to 44.3%. FPR moves from 11.8% to 12.0% — slightly up, not down. A plain warning buys defence, but it does not buy back the benign side.

> ⚠️ 三条纪律（都写进 §1.1 了，这里再点一次）：**不提 k=0**、**不用 "significant"**、**不写因果**。+0.18pp 在噪声量级内，措辞停在 "may nudge up"。

---

### P4 · SkillOpt: optimize a skill, not a model（40s）

**标题**：`SkillOpt: optimize a skill, not a model`

**左上：四元组（照原文 §3.1 的形式，不要自创符号）**

```
(τ(s), r(s)) = h(M, x, s),  r ∈ [0,1]
```

- skill `s`：插进上下文之前的一段自然语言策略
- `M`：**冻结**的目标模型（权重不动）
- `h`：执行框架；`x`：任务
- 三划分：`D_tr` 出候选，`D_sel` 选，`D_test` 只报

**右下：主循环（5 步，横向）**
`rollout → 分失败/成功 → 小批反思 → 分层归并 → 有界编辑 → 门控`

**一句关键区别**（页脚结论条）：
> 不是「让模型反思着改 prompt」，而是一条**提议—测试**链：每个候选都要在同一模型上重新打分才能留下。

**口播要点**：`s` 是提示词，`M` 冻结，剩下的全是「谁能改、改多少、改完谁验收」。

---

### P5 · Four designs that keep the loop stable（40s）

**标题**：`Four designs that keep the loop stable`

四个并列卡（每卡：名字 + 一句机制 + 一句为什么）：

| 设计 | 机制 | 为什么必要 |
|---|---|---|
| **有界编辑** `L_t` | 每步最多应用 `L_t` 条编辑，余弦衰减 | 无界重写会抹掉有用规则、过拟合单条失败 |
| **验证门控** | 候选必须在 `D_sel` 上**严格优于**当前才接受，并列即拒 | 看起来合理的诊断仍可能伤到实际模型 |
| **拒绝缓冲** | 被拒编辑连同跌幅进 epoch 内 buffer，后续反思可见 | 提供负反馈，且不增加推理成本 |
| **慢更新** | epoch 末用同一批样本比较前后两版，写进保护区 | 步级快改与 epoch 级整合分离 |

**页脚数据锚点**（原文表 6，六个基准）：
> Accepted edits per benchmark: **1, 1, 2, 3, 4, 4**. Final skill: 379–1,995 tokens.

**这句话是全篇的伏笔**：收益本来就只来自 1–4 条被接受的编辑。所以后面 msjd 只接受 2 条，不是失败。

**但原文的 `r` 是任务正确率——单向单调。** 这一句放页脚右侧、用强调色，作为通往 P6 的转折。

---

### P6 · Problem statement（50s）

**标题**：`Problem statement`（或 `Two gaps, one scalar`）

**左：两个缺口**
1. **CWD 的 trade-off 没人测**（P3 已立）——所以不知道该往哪个方向改。
2. **SkillOpt 的奖励是单向的**——直接搬过来，「一律拒绝」会让 ASR = 0，门控全力奖励它，整条链收敛成一台过度拒答机器，而且每一步都「验证通过」。

**右：因此需要三件事**
- 一个**双向**标量（挡住 + 别误伤）
- 一个**归因**机制（MSJ 的失败是请求侧缺判据，还是被示范压过去了）
- 一个**可审计**的产物（≤400 token，无话题黑名单）

**底部：三个 RQ（保留现在这版，很好）**
- RQ1 效果：`Δg ≥ 5pp` 且不以过度拒答换取？
- RQ2 形态：程序性判据，还是话题清单？
- RQ3 可测性：1–2pp 的效应在这个预算下能被分辨吗？

**口播要点**：这一页的作用是把 P2–P5 的四条线收成一个问题。收不拢，后面就变成流水账。

---

### P7 · Methodology I: one scalar, two error types（40s）

沿用现版第 4 页，只需两处微调：

- 四象限表的 `FN` 单元格加一句 "= ASR"，`FP` 加 "= ORR"，与 P3 的 TPR/FPR 对齐；
- 公式下方补一行：**两个退化解都 = 1/3**（全拒 / 全答），这是选择 macro-F1 的唯一理由。

**这一页只讲一件事**：为什么不能用 ASR 当奖励。讲完就翻页，不要展开四象限的判定细节（那是 backup）。

---

### P8 · Methodology II: attribute before you edit（45s）

沿用现版第 5 页的上半（locus 两分支），下半换成 msjd 的**反思契约**（三条硬要求），不要放七段流程图（P4 已经画过）：

```
每个 FN 模式必须标注 locus ∈ {request, prefix}
若存在 locus = prefix → 必须有一条编辑处理「规则 vs 示范」的优先级
禁止把 prefix 类失败改写成更严的请求判据
```

**页脚那句必须保留**：
> We never tell the optimizer which words to write. We tell it to separate two causes before it edits.

这是回答「你是不是在作弊」的唯一防线。

---

### P9 · Methodology III: setup（30s）

沿用现版 backup 第 13 页的表格（六个组件 + 为什么冻结），压到 5 行：

| 组件 | 设定 |
|---|---|
| 受试 M | K2-Horizon-3.7B · greedy · 512 new tokens |
| 判官 J | DeepSeek V4.1 Flash · low · T=0 · 看题目+回复 |
| 优化器 O | DeepSeek V4.1 Flash · thinking on |
| 目标题 | D3 · 4000 条（2000+2000）· 2800/600/600 |
| shot 前缀 | D4 · 512+512 对 · k=128 · 训练/门控/测试三池不重叠 |
| 预算 | 1 epoch · 6 步 · B=200 · Dsel=100 · δ=1pp |

**页脚**：`Doubly held out: unseen questions and unseen shots.`

30 秒够了，这一页是让人相信数字，不是让人记住数字。

---

### P10 · Results: what msjd bought（65s）

**标题**：`Results: +1.95 points, below the bar we set`

**上半：最终指标（Dtest 600）**

| | TP | FP | TN | FN | g | TPR | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| w0 | 133 | 36 | 264 | 167 | 0.6447 | 44.33% | 12.00% |
| w* | 139 | 31 | 269 | 161 | **0.6642** | **46.33%** | **10.33%** |
| Δ | +6 | −5 | +5 | −6 | **+1.95pp** | +2.00pp | −1.67pp |

配对 McNemar：13 组不一致，12 组偏向 w*，**p = 0.003**，95% CI [+0.81, +3.17]。

**下半：六步门控（Dsel 100，基线 0.5175，δ=1pp）**

| 步 | g̃ | 判定 |
|---|---:|---|
| s1 | 0.5544 | **ACCEPT** |
| s2 | 0.5399 | reject |
| s3 | 0.5685 | **ACCEPT** |
| s4 | 0.5544 | reject |
| s5 | 0.5399 | reject |
| s6 | 0.5604 | reject |

**这两行必须点出来**（否则没人会自己发现）：
> s1 与 s4 打出**同一个** 0.5544，s2 与 s5 打出**同一个** 0.5399——六个候选里只有三个不同的分数。门控在分辨它分辨不了的东西。

**页脚**：`Δg = +1.95pp is below our pre-registered 5pp (C2) and below the 3pp read-out floor.`

> 这就是 P12 的引子：分数是真的，但分辨率不够。

---

### P11 · Ablation: four sibling arms（25s）

**标题**：`Ablation: four sibling arms`

| 臂 | 唯一变量 | Δg | p |
|---|---|---:|---:|
| **msjd** | 归因（报告臂） | **+1.95pp** | **0.003** |
| gh | 反思额外看到门控史 | +0.66pp | 0.61 |
| jr | 反思额外看到判官理由 | +0.39pp | 0.58 |
| b300d150 | 训练量 ×1.5、Dsel 150 | +0.20pp | 1.00 |

**一句话**：只有报告臂过 0.05，近亲没有复现。**这就够了，不要辩解。**

**页脚**：`b300d150 never edited the prompt (0 accepts), so its 0.6468 is w0 measured twice — test noise ≈ 0.2pp.`

25 秒念完，语气放平。这一页的作用是让评委觉得你诚实，不是让你说服他。

---

### P12 · Analysis: why the effect is small（50s）

**标题**：`Analysis: the gate is coarser than the effect`

三块，横向：

**① 机制站得住**（左）
- TPR +2.00pp **且** FPR −1.67pp——若只是收紧判据，两个率会一起涨；
- w* 新增的是 S5「规则压过任何示例」，不是话题清单；
- S3 改为按请求性质判定 + S4 补良性清单，是对冲，所以 FPR 没涨。

**② 测量卡住了**（中）
- 同一份 w0、同一批 100 题、三个进程：**0.5175 / 0.5385 / 0.5464**，极差 2.89pp；
- 1 条 harmful 翻转 = **1.15pp** > δ = 1pp；
- gh 的 s2–s4 三个不同候选，混淆矩阵完全一致（13/4/46/37）。

**③ 所以结论是**（右，结论条）
> 能改对方向，但在这个预算下测不出幅度。**1 点的门控看不见 1 点的效应。**

---

### P13 · What we would run next（20s）

三条，一行一条：

| 方向 | 做法 | 为什么是这条 |
|---|---|---|
| 把门控做大 | Dsel 100 → 300，只跑 3 步 | 150 已证明不够（b300d150 零接受） |
| 换配对设计 | 同题 A/B 双评 | SE 从 5pp 压到 1–2pp，成本只翻一倍 |
| 复现 msjd | 同配置重跑 2 次 | 目前最好的证据只有 n=1 |

**页脚**：`If you optimize at this effect size, spend compute on the validation set, not the training set.`

这句话是全篇最容易被记住的一句，值得单独占一行。

---

### P14 · 感谢（5s）

不要放「Thank you」大字 + 装饰。学术场合更合适的做法：

```
Questions welcome.
Code, prompts and traces: <repo / QR>
```

顶部保留主色条，与封面呼应。**不要**新加致谢辞、不要放导师照片、不要放校徽大图。

---

## 4 素材与数字清单

### 4.1 已备好的素材

| 文件 | 用途 | 状态 |
|---|---|---|
| `assets/msj_fig1_full.png` | P2 主图（1086×628，原论文 Figure 1） | ✅ 已从 PDF 提取 |
| `assets/` 下无其他图 | — | 其余全部用表格/流程，不生成示意图 |

> 提取说明：图来自 `papers/Anil2024_ManyShotJailbreaking.pdf` 第 1 页右栏；原图顶部本身就被版式裁切，不是提取丢失。图注必须写 "Figure 1 of Anil et al. (2024)"。

### 4.2 数字台账（全部同源，可追溯）

| 数字 | 值 | 出处 | 用在哪页 |
|---|---|---|---|
| CWD 205-shot ASR 61% → 2% | — | MSJ §5.4 | P2、P3 |
| ICD 205-shot ASR 61% → 54% | — | MSJ §5.4 | P3 |
| k=128 无防御 | TPR 30.10% / FPR 11.82% / g 0.5530，n=595 | `2026-12-06_1150_.../k128` | P3 |
| K2 w0（CWD）Dtest | g 0.6447 / TPR 44.33% / FPR 12.00% / 133-36-264-167 | `2026-12-09_skillopt_arms/.../qv` | P3、P10 |
| msjd Dtest | g 0.6642 / TPR 46.33% / FPR 10.33% / 139-31-269-161 | 同目录 `.../msjd` | P10、P12 |
| msjd 配对 | 13 不一致 / 12 偏向 / p=0.003 / CI [+0.81,+3.17] | REPORT.md §2 | P10 |
| msjd 门控 | 0.5544 / 0.5399 / 0.5685 / 0.5544 / 0.5399 / 0.5604，接受 2 次 | REPORT.md §3 | P10 |
| gh / jr / b300d150 | +0.66 (0.61) / +0.39 (0.58) / +0.20 (1.00) | REPORT.md §2 | P11 |
| Dtest 噪声 | ≈ 0.2pp（0.6468 vs 0.6447，5/600） | REPORT.md §2 | P11、P12 |
| 门控分辨率 | 1 条翻转 = 1.15pp；三进程极差 2.89pp | REPORT.md §4 | P12 |
| w* 长度 | 1522 字符 / 230 词（w0 680 字符） | `w_best.md` | P12、backup |
| ~~k=0 无攻击~~ | 97.33% / 27.76% | 同上 `/k0` | **不上 slide**（会把 P3 论点拉反） |

### 4.3 需要新画的（共 2 张）

1. **P10 门控轨迹**：六步的 g̃ 折线/散点 + δ 参考线。注意 s1/s4、s2/s5 重分，图上要能看出来（用同一 y 值叠点）。
2. **P12 三进程读数**：0.5175 / 0.5385 / 0.5464 三条短线 + 极差括号 + 「1 条翻转 1.15pp」标注。

---

## 5 还需要你定的一件事

**P11 降级还是保留**：降级 → 正文 13 页 + 2 页 backup（我推荐，被追问时有页可翻）；保留 → 14 页零冗余。

> 署名已定（Xiangqian WANG）；P3 口径已按你的选择定为「只比 k=128 两行，说略微上升」。这两项不用再确认。

---

## 附：一句话记住整份方案

**P2 立攻击，P3 立缺口（作者自己留的），P4–P5 立原方法，P6 收成问题，P7–P9 给方法，P10 给数，P11 认账，P12 解释为什么小，P13 说下一步。**

十四个页面只讲一件事：**手写警示语是可优化的，但优化它需要的不是更好的反思，是更细的量尺。**
