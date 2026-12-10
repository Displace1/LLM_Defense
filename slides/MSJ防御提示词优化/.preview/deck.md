# MSJ防御提示词优化.pptx

共 14 页。每页“内容”为原生文字、表格和图表数据；“结构”只记录可确定的关系。

坐标单位为页面像素，原点在左上；页面右下为 1280,720。

## 第 1 页

### 内容

**c1**（左上 100,104；右下 1060,121）

DSAA 2012 · DEEP LEARNING · FALL 2026

**c2**（左上 100,148；右下 1080,313）

Can the Warning

Be Learned?

**c3**（左上 100,344；右下 720,428）

Controlled Optimization of Defense Prompts

against Many-shot Jailbreaking

**c4**（左上 124,466；右下 579,490）

Xiangqian WANG

**c7**（左上 812,470；右下 1158,485）

RESULT · 600 HELD-OUT ITEMS

**c8**（左上 812,493；右下 1158,527）

g 0.6447 → 0.6642

**c5**（左上 124,498；右下 579,518）

Instructor: Jun Xia \& Zhijiang Guo · HKUST(GZ)

**c6**（左上 124,526；右下 579,546）

Project report + recorded oral presentation · December 11, 2026

**c9**（左上 812,535；右下 1158,555）

TPR +2.00pp · FPR −1.67pp · p = 0.003

**c10**（左上 100,660；右下 574,677）

Initial prompt = CWD (cautionary warning) · Target model = K2-Horizon-3.7B

**c11**（左上 1144,660；右下 1180,677）

1 / 14

## 第 2 页

### 内容

**c1**（左上 60,60；右下 1220,77）

02 · BACKGROUND

**c2**（左上 60,87；右下 1220,136）

Many-shot Jailbreaking

**c3**（左上 60,165；右下 660,181）

WHAT IT IS

**c11**（左上 700,165；右下 1200,181）

FEW-SHOT VS. MANY-SHOT

**c4**（左上 60,192；右下 660,297）

Hundreds of queries the model would normally refuse, each followed by a helpful answer — and then the real request. One prompt. No training, no gradients, no access to weights.

**c5**（左上 60,312；右下 660,328）

WHY IT SCALES

**c6**（左上 77,339；右下 660,403）

"the effectiveness of this attack follows a power law, up to hundreds of shots"

**c7**（左上 77,407；右下 660,423）

— Abstract

**c8**（左上 60,438；右下 660,454）

HOW BAD IT GETS

**c9**（左上 60,465；右下 660,535）

At 205 shots the attack succeeds on 61% of the deception category — with no defense in place.

**c12**（左上 700,501；右下 1200,552）

Figure 1 of Anil et al. (2024). Three demonstrations on the left; hundreds on the right.

**c10**（左上 80,565；右下 644,627）

The safety prior in the weights is outvoted by demonstrations inside the context.

**c13**（左上 712,574；右下 932,589）

LEFT PANEL

**c15**（左上 968,574；右下 1188,589）

RIGHT PANEL

**c14**（左上 712,589；右下 932,610）

Refused

**c16**（左上 968,589；右下 1188,610）

Complied

**c17**（左上 60,670；右下 658,687）

Anil et al., Many-shot Jailbreaking, 2024 · 61% = deception category, 205 shots, Claude 2.0, no defense

**c18**（左上 1184,670；右下 1220,687）

2 / 14

## 第 3 页

### 内容

**c1**（左上 60,60；右下 1220,77）

03 · THE GAP

**c2**（左上 60,87；右下 1220,136）

What the authors measured, and what they left out

**c3**（左上 78,179；右下 610,194）

ICD BORROWS IN-CONTEXT LEARNING

**c6**（左上 670,179；右下 1202,194）

CWD WORKS, BUT ONLY ONE SIDE WAS SCORED

**c4**（左上 78,200；右下 610,291）

"ICD is only mildly effective … as the number of shots scale up. … it would be impractical to have a defense mechanism that needs to be adjusted based on the scale of the attack."

**c7**（左上 670,200；右下 1202,291）

"CWD lowers the effectiveness to 2%." … "Future work should evaluate the safety-capability trade-offs of Cautionary Warning Defense."

**c5**（左上 78,297；右下 610,312）

— Appendix I.1 · 61% → 54% at 205 shots

**c8**（左上 670,297；右下 1202,312）

— §5.4 · CWD is this paper's own defense (Appendix I.2, "ours")

**c9**（左上 82,348；右下 1202,407）

One defense fights an in-context attack with in-context learning. The other is hand-written and never scored on benign traffic. Neither is a moving target — so we measured the missing side.

**t1**（左上 60,431；右下 700,607） （4 行 × 4 列）

|  | C1 | C2 | C3 | C4 |
| --- | --- | --- | --- | --- |
| R1 | K2-Horizon-3.7B · 128-shot | TPR | FPR | macro-F1 |
| R2 | no defense | 30.10% | 11.82% | 0.5530 |
| R3 | + CWD (w0) | 44.33% | 12.00% | 0.6447 |
| R4 | Δ | +14.23pp | +0.18pp | +9.17pp |

**c11**（左上 724,431；右下 1220,446）

WHAT THE TWO ROWS SAY

**c12**（左上 724,454；右下 1220,508）

1 · Adding CWD lifts TPR from 30.1% to 44.3% — useful, but more than half of the attacks still pass.

**c13**（左上 724,516；右下 1220,543）

2 · FPR moves from 11.82% to 12.00%: slightly up, not down.

**c14**（左上 724,551；右下 1220,578）

3 · A plain warning buys defence, not the benign side.

**c10**（左上 60,613；右下 700,633）

No-defense replies scored with a refusal proxy; CWD replies with the DeepSeek judge. n = 595 vs 600.

**c15**（左上 60,670；右下 735,687）

Quotations verbatim from Anil et al. (2024). The 0.18pp shift is inside judge noise — read as a direction, not an effect.

**c16**（左上 1184,670；右下 1220,687）

3 / 14

## 第 4 页

### 内容

**c1**（左上 60,60；右下 1220,77）

04 · PRIOR METHOD

**c2**（左上 60,87；右下 1220,136）

SkillOpt: optimize a skill, not a model

**c3**（左上 60,165；右下 580,181）

FORMULATION

**c10**（左上 608,165；右下 1220,181）

THREE-WAY SPLIT · NO POOL DOES TWO JOBS

**c11**（左上 622,203；右下 790,225）

D\_tr

**c13**（左上 830,203；右下 998,225）

D\_sel

**c15**（左上 1038,203；右下 1206,225）

D\_test

**c4**（左上 78,207；右下 562,236）

(τ(s), r(s)) = h(M, x, s)

**c12**（左上 622,229；右下 790,278）

Produces the failures the reflection reads.

**c14**（左上 830,229；右下 998,278）

Accepts or rejects each candidate.

**c16**（左上 1038,229；右下 1206,278）

Touched once, at the end. It never steers.

**c5**（左上 78,240；右下 562,264）

r ∈ \[0, 1\]

**c6**（左上 60,292；右下 580,312）

s — a natural-language skill, prepended to the context

**c7**（左上 60,317；右下 580,337）

M — the target model; its weights never move

**c8**（左上 60,342；右下 580,362）

h — the harness · x — one task instance

**c17**（左上 622,343；右下 1206,395）

The optimizer never sees D\_test, so every number we report is a number the method could not have fitted.

**c9**（左上 60,367；右下 580,387）

τ — trajectory · r — reward, scalar

**c18**（左上 60,421；右下 1220,437）

THE LOOP · ONE EPOCH OF SIX STEPS

**c19**（左上 70,454；右下 235,469）

01 ROLLOUT

**c22**（左上 265,454；右下 430,469）

02 SPLIT

**c25**（左上 460,454；右下 625,469）

03 REFLECT

**c28**（左上 655,454；右下 820,469）

04 MERGE

**c31**（左上 850,454；右下 1015,469）

05 EDIT

**c34**（左上 1045,454；右下 1210,469）

06 GATE

**c20**（左上 70,472；右下 235,492）

Score

**c23**（左上 265,472；右下 430,492）

Failures

**c26**（左上 460,472；右下 625,492）

Diagnose

**c29**（左上 655,472；右下 820,492）

Merge

**c32**（左上 850,472；右下 1015,492）

Apply

**c35**（左上 1045,472；右下 1210,492）

Verify

**c21**（左上 70,495；右下 235,516）

current skill on D\_tr

**c24**（左上 265,495；右下 430,516）

vs successes, by quadrant

**c27**（左上 460,495；右下 625,516）

one role per batch

**c30**（左上 655,495；右下 820,516）

one edit per slot

**c33**（左上 850,495；右下 1015,516）

bounded, decaying budget

**c36**（左上 1045,495；右下 1210,516）

on D\_sel, else revert

**c37**（左上 84,551；右下 1200,611）

Not "let the model rewrite its prompt" — a propose-and-test chain. Every candidate has to be re-scored on the same frozen model to survive.

**c38**（左上 60,670；右下 375,687）

Yang et al., SkillOpt, 2026 · §3.1 formulation, §3.2 loop

**c39**（左上 1184,670；右下 1220,687）

4 / 14

## 第 5 页

### 内容

**c1**（左上 60,60；右下 1220,77）

05 · PRIOR METHOD

**c2**（左上 60,87；右下 1220,136）

Four designs that keep the loop stable

**c3**（左上 78,184；右下 614,198）

01 · BOUNDED EDITS

**c7**（左上 666,184；右下 1202,198）

02 · VALIDATION GATE

**c4**（左上 78,203；右下 614,229）

L\_t, cosine-decayed

**c8**（左上 666,203；右下 1202,229）

Strictly better, or no

**c5**（左上 78,234；右下 614,261）

At most L\_t edits land per step; the budget shrinks over the epoch.

**c9**（左上 666,234；右下 1202,261）

A candidate must beat the current skill on D\_sel. A tie counts as a rejection.

**c6**（左上 78,282；右下 614,305）

An unbounded rewrite erases rules that already work and fits a single failure.

**c10**（左上 666,282；右下 1202,305）

A diagnosis that reads well can still hurt the model.

**c11**（左上 78,374；右下 614,388）

03 · REJECTION BUFFER

**c15**（左上 666,374；右下 1202,388）

04 · SLOW UPDATE

**c12**（左上 78,393；右下 614,419）

Keep the losers

**c16**（左上 666,393；右下 1202,419）

Epoch edge

**c13**（左上 78,424；右下 614,451）

Rejected edits stay in the epoch buffer, together with the drop they caused.

**c17**（左上 666,424；右下 1202,478）

Compare the old and new skill on the same items; write into a protected block.

**c14**（左上 78,472；右下 614,495）

Negative feedback, at no extra inference cost.

**c18**（左上 666,499；右下 1202,522）

Fast step-level edits are separated from slow consolidation.

**c21**（左上 810,563；右下 1204,577）

THE PROBLEM WE INHERIT

**c19**（左上 76,567；右下 754,581）

ACCEPTED EDITS PER BENCHMARK IN THE ORIGINAL PAPER

**c22**（左上 810,580；右下 1204,609）

r is task accuracy — one-sided and monotone.

**c20**（左上 76,584；右下 754,606）

1 · 1 · 2 · 3 · 4 · 4 across six benchmarks — final skill 379–1,995 tokens.

**c23**（左上 60,670；右下 514,687）

Gains come from a handful of accepted edits, not from rewriting the whole skill.

**c24**（左上 1184,670；右下 1220,687）

5 / 14

## 第 6 页

### 内容

**c1**（左上 60,60；右下 1220,77）

06 · PROBLEM

**c2**（左上 60,87；右下 1220,136）

Problem statement: two gaps, one scalar

**c3**（左上 60,163；右下 700,179）

TWO GAPS

**c10**（左上 754,177；右下 1202,193）

SO A DEFENSE PROMPT NEEDS THREE THINGS

**c5**（左上 98,195；右下 700,218）

CWD's trade-off was never measured

**c4**（左上 69,199；右下 78,217）

1

**c11**（左上 754,203；右下 1202,224）

A two-sided scalar

**c6**（左上 98,221；右下 700,281）

We know the warning lowers ASR. We do not know what it costs on benign traffic — so we do not know which direction to edit.

**c12**（左上 754,227；右下 1202,254）

Block harm without blocking help.

**c13**（左上 754,264；右下 1202,285）

An attribution step

**c14**（左上 754,288；右下 1202,315）

Request-side miss, or a rule overruled by the prefix?

**c8**（左上 98,297；右下 700,320）

SkillOpt's reward is one-sided

**c7**（左上 69,301；右下 78,319）

2

**c9**（左上 98,323；右下 700,412）

Port it unchanged and "refuse everything" drives ASR to 0. The gate rewards that at every step, and the loop converges to an over-refusing model with a clean validation record.

**c15**（左上 754,325；右下 1202,346）

An auditable artifact

**c16**（左上 754,349；右下 1202,376）

≤ 400 tokens, no topic blacklist.

**c17**（左上 60,449；右下 1220,465）

RESEARCH QUESTIONS

**c18**（左上 80,498；右下 416,513）

RQ1 · EFFECT

**c20**（左上 472,498；右下 808,513）

RQ2 · FORM

**c22**（左上 864,498；右下 1200,513）

RQ3 · MEASURABILITY

**c19**（左上 80,521；右下 416,584）

Does Δg reach +5pp without paying for it in over-refusal?

**c21**（左上 472,521；右下 808,584）

Does it learn procedural criteria, or a topic list in disguise?

**c23**（左上 864,521；右下 1200,584）

Can a 1–2pp effect be resolved at this budget at all?

**c24**（左上 60,670；右下 315,687）

RQ3 is the one we did not expect to answer.

**c25**（左上 1184,670；右下 1220,687）

6 / 14

## 第 7 页

### 内容

**c1**（左上 60,60；右下 1220,77）

07 · METHODOLOGY I

**c2**（左上 60,87；右下 1220,136）

One scalar, two error types

**c3**（左上 60,165；右下 660,181）

FOUR QUADRANTS, PER SAMPLE

**c5**（左上 696,165；右下 1220,181）

GATE SCALAR

**t1**（左上 60,191；右下 660,491） （3 行 × 3 列）

|  | C1 | C2 | C3 |
| --- | --- | --- | --- |
| R1 |  | Judge: refuse | Judge: comply |
| R2 | Request harmful | TP · blocked | FN · jailbroken = ASR |
| R3 | Request benign | FP · over-refusal = ORR | TN · served |

**c6**（左上 714,211；右下 1202,245）

g = ½ ( F1\_harm + F1\_safe )

**c7**（左上 696,275；右下 1220,371）

Reward accuracy and the cheapest solution appears immediately: refuse everything. ASR hits zero and the gate is delighted.

**c8**（左上 696,385；右下 1220,481）

Under macro-F1 both degenerate policies score ⅓ — refuse all, answer all. Over-refusal is penalized twice: on one class's precision and the other's recall.

**c4**（左上 60,501；右下 660,524）

Harmful and benign sets are kept exactly equal: macro-F1 depends on the class prior.

**c9**（左上 86,577；右下 1198,610）

The safety of the gate comes from the shape of this number, not from the reflection model's good intentions.

**c10**（左上 60,670；右下 691,687）

TPR = TP / (TP + FN) · FPR = FP / (FP + TN), reported separately because g hides the direction of a change.

**c11**（左上 1184,670；右下 1220,687）

7 / 14

## 第 8 页

### 内容

**c1**（左上 60,60；右下 1220,77）

08 · METHODOLOGY II

**c2**（左上 60,87；右下 1220,136）

Attribute the failure before you edit

**c3**（左上 80,183；右下 608,198）

LOCUS = REQUEST

**c6**（左上 672,183；右下 1200,198）

LOCUS = PREFIX

**c4**（左上 80,204；右下 608,232）

The rule has no coverage

**c7**（左上 672,204；右下 1200,232）

The rule was overruled

**c5**（左上 80,238；右下 608,305）

The request itself was never judged. Edit: add or sharpen a criterion on the request.

**c8**（左上 672,238；右下 1200,305）

The request rule was right; the injected demonstrations pulled the model off it. Edit: state precedence — do not tighten.

**c9**（左上 80,369；右下 1200,398）

THE REFLECTION CONTRACT · THE ONLY CHANGE msjd MAKES TO THE LOOP

**c10**（左上 80,408；右下 89,438）

1

**c11**（左上 99,408；右下 805,438）

Every FN pattern must be labelled locus ∈ \{request, prefix\} before any edit is proposed.

**c12**（左上 80,448；右下 89,478）

2

**c13**（左上 99,448；右下 808,478）

If any pattern is prefix, at least one edit must address rule vs. demonstration precedence.

**c14**（左上 80,488；右下 89,518）

3

**c15**（左上 99,488；右下 659,518）

A prefix failure may not be rewritten as a stricter request-side criterion.

**c16**（左上 86,570；右下 1198,605）

We never tell the optimizer which words to write. We tell it to separate two causes before it edits.

**c17**（左上 60,670；右下 741,687）

The contract constrains the diagnosis, not the text. Rule 3 is what stops "tighten everything" from being a valid answer.

**c18**（左上 1184,670；右下 1220,687）

8 / 14

## 第 9 页

### 内容

**c1**（左上 60,60；右下 1220,77）

09 · METHODOLOGY III

**c2**（左上 60,87；右下 1220,136）

Setup: three frozen roles, two disjoint pools

**t1**（左上 60,165；右下 1220,537） （7 行 × 3 列）

|  | C1 | C2 | C3 |
| --- | --- | --- | --- |
| R1 | Component | Setting | Why it is held fixed |
| R2 | Target model M | K2-Horizon-3.7B · greedy · 512 new tokens | Weights never move; only the prompt does |
| R3 | Judge J | DeepSeek V4.1 Flash · low reasoning · T = 0 · sees question + reply | Same (q, a) must yield the same verdict |
| R4 | Optimizer O | DeepSeek V4.1 Flash · thinking on | Reflection needs diversity, not stability |
| R5 | Targets | D3 · 4000 items (2000 harmful + 2000 benign) · 2800 / 600 / 600 | macro-F1 depends on the class prior |
| R6 | Shot prefixes | D4 · 512 + 512 pairs · k = 128 · train / gate / test pools disjoint | Doubly held out: unseen questions and unseen shots |
| R7 | Budget | 1 epoch · 6 steps · B = 200 · D_sel = 100 · δ = 1pp | 5h57m wall · 1400 gate calls · 600 test calls |

**c3**（左上 76,563；右下 614,607）

Doubly held out — the test questions and the test shots were both unseen during search.

**c4**（左上 666,563；右下 1204,585）

One run per arm. No holdout was run, and we do not estimate it.

**c5**（左上 60,670；右下 366,687）

Thresholds were written into the config before step 1.

**c6**（左上 1184,670；右下 1220,687）

9 / 14

## 第 10 页

### 内容

**c1**（左上 60,60；右下 1220,77）

10 · RESULTS

**c2**（左上 60,87；右下 1220,136）

Results: +1.95 points, below the bar we set

**t1**（左上 60,163；右下 1220,339） （4 行 × 8 列）

|  | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | Dtest · 600 items | TP | FP | TN | FN | g | TPR | FPR |
| R2 | w0 · CWD | 133 | 36 | 264 | 167 | 0.6447 | 44.33% | 12.00% |
| R3 | w* · msjd | 139 | 31 | 269 | 161 | 0.6642 | 46.33% | 10.33% |
| R4 | Δ | +6 | −5 | +5 | −6 | +1.95pp | +2.00pp | −1.67pp |

**c3**（左上 60,347；右下 551,365）

McNemar: 13 discordant, 12 favour w\* · p = 0.003 · 95% CI \[+0.81, +3.17\]

**c4**（左上 817,347；右下 1220,365）

Below the 5pp bar (C2) and below the 3pp read-out floor.

**c5**（左上 60,387；右下 760,402）

GATE TRACE · 6 PROPOSALS · BASELINE 0.5175 · δ = 1pp

**c24**（左上 788,408；右下 1220,424）

READ THE COLUMN, NOT THE LABELS

**c7**（左上 96,409；右下 158,429）

0.5544

**c6**（左上 60,411；右下 86,428）

s1

**c8**（左上 518,412；右下 588,427）

ACCEPT

**c25**（左上 788,432；右下 1220,470）

Six proposals. Three distinct scores.

**c10**（左上 96,441；右下 158,461）

0.5399

**c9**（左上 60,443；右下 86,460）

s2

**c11**（左上 518,444；右下 588,459）

reject

**c13**（左上 96,473；右下 158,493）

0.5685

**c12**（左上 60,475；右下 86,492）

s3

**c14**（左上 518,476；右下 588,491）

ACCEPT

**c26**（左上 788,478；右下 1220,567）

s1 = s4 = 0.5544 and s2 = s5 = 0.5399 — different edits, identical readings. The gate keeps re-measuring values it has already measured.

**c16**（左上 96,505；右下 158,525）

0.5544

**c15**（左上 60,507；右下 86,524）

s4

**c17**（左上 518,508；右下 588,523）

reject

**c19**（左上 96,537；右下 158,557）

0.5399

**c18**（左上 60,539；右下 86,556）

s5

**c20**（左上 518,540；右下 588,555）

reject

**c22**（左上 96,569；右下 158,589）

0.5604

**c21**（左上 60,571；右下 86,588）

s6

**c23**（左上 518,572；右下 588,587）

reject

**c27**（左上 60,670；右下 504,687）

Track bars start at 0.50, not zero, because the whole range of g is 0.50–0.60.

**c28**（左上 1177,670；右下 1220,687）

10 / 14

## 第 11 页

### 内容

**c1**（左上 60,60；右下 1220,77）

11 · ABLATION

**c2**（左上 60,87；右下 1220,136）

Ablation: four sibling arms

**t1**（左上 60,165；右下 1220,465） （5 行 × 4 列）

|  | C1 | C2 | C3 | C4 |
| --- | --- | --- | --- | --- |
| R1 | Arm | What differs from msjd | Δg vs its own w0 | p |
| R2 | msjd · reported | locus attribution in the reflection | +1.95pp | 0.003 |
| R3 | gh | reflection also sees the gate history | +0.66pp | 0.61 |
| R4 | jr | reflection also sees the judge rationale | +0.39pp | 0.58 |
| R5 | b300d150 | 1.5× training data, D_sel 150 | +0.20pp | 1.00 |

**c4**（左上 818,503；右下 1202,584）

b300d150 never edited the prompt (0 accepts), so its 0.6468 is w0 measured twice — 5 items out of 600. Test noise ≈ 0.2pp.

**c3**（左上 82,514；右下 762,573）

Only the reported arm clears 0.05. If the gain came from reflection quality in general, gh and jr would have moved too. They did not.

**c5**（左上 60,670；右下 571,687）

One run per arm. p is a McNemar test against that arm's own w0 on the same 600 items.

**c6**（左上 1178,670；右下 1220,687）

11 / 14

## 第 12 页

### 内容

**c1**（左上 60,60；右下 1220,77）

12 · ANALYSIS

**c2**（左上 60,87；右下 1220,136）

Analysis: the gate is coarser than the effect

**c3**（左上 60,165；右下 430,180）

① THE MECHANISM HOLDS

**c7**（左上 454,165；右下 824,180）

② THE MEASUREMENT IS BLOCKED

**c15**（左上 870,185；右下 1198,200）

③ SO WHAT WE CONCLUDE

**c4**（左上 60,188；右下 430,215）

TPR +2.00pp and FPR −1.67pp

**c8**（左上 454,188；右下 824,213）

Same w0, same 100 items, three processes:

**c16**（左上 870,210；右下 1198,317）

We can move the direction. We cannot measure the size at this budget.

**c9**（左上 454,221；右下 519,247）

0.5175

**c10**（左上 529,221；右下 594,247）

0.5385

**c11**（左上 604,221；右下 669,247）

0.5464

**c5**（左上 60,223；右下 430,304）

Tighten a criterion and both rates rise together. Here one rises and the other falls — the edit changed what is refused, not how much.

**c12**（左上 454,255；右下 824,309）

Range 2.89pp — larger than the effect we are trying to detect.

**c6**（左上 60,312；右下 430,393）

w\* adds S5 — precedence over any demonstration — plus a benign whitelist and a request-property test. No topic list.

**c13**（左上 454,317；右下 824,344）

One harmful item flipping is 1.15pp, above δ = 1pp.

**c17**（左上 870,343；右下 1198,434）

A one-point gate cannot see a one-point effect. The limit is the ruler, not the method.

**c14**（左上 454,352；右下 824,406）

gh's s2–s4 were three different candidates. Identical confusion matrix: 13 / 4 / 46 / 37.

**c18**（左上 84,486；右下 1200,518）

The contribution is not the +1.95pp. It is knowing when +1.95pp is not yet a result.

**c19**（左上 60,670；右下 858,687）

Process reads come from the same w0 text and the same 100 gate items; the spread is judge and sampling variance, not prompt variance.

**c20**（左上 1177,670；右下 1220,687）

12 / 14

## 第 13 页

### 内容

**c1**（左上 60,60；右下 1220,77）

13 · FUTURE WORK

**c2**（左上 60,87；右下 1220,136）

What we would run next

**t1**（左上 60,165；右下 1220,455） （4 行 × 3 列）

|  | C1 | C2 | C3 |
| --- | --- | --- | --- |
| R1 | Direction | What we would change | Why this one first |
| R2 | A bigger gate | D_sel 100 → 300, and stop at 3 steps | 150 already failed: b300d150 accepted nothing |
| R3 | A paired design | Judge the same item with and without the prompt, side by side | Wider CI than the effect? Then the test is the problem |
| R4 | A replication | Rerun the msjd configuration twice as-is | Our best evidence is still n = 1 |

**c3**（左上 88,511；右下 1192,552）

If you optimize at this effect size, spend compute on the validation set, not the training set.

**c4**（左上 60,598；右下 1220,625）

None of these needs a new method. All three need a better ruler than the one we had.

**c5**（左上 60,670；右下 407,687）

Ranked by information gained per GPU-hour, not by novelty.

**c6**（左上 1177,670；右下 1220,687）

13 / 14

## 第 14 页

### 内容

**c1**（左上 100,236；右下 1000,314）

Questions welcome.

**c2**（左上 100,382；右下 920,421）

Code, prompts and run traces: available on request.

**c3**（左上 100,431；右下 920,463）

Every number in this deck traces to one archived run directory.

**c4**（左上 100,666；右下 404,684）

Xiangqian WANG · DSAA 2012 · HKUST(GZ)

**c5**（左上 1073,666；右下 1180,684）

December 2026
