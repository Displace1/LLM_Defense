# MSJ防御提示词优化.pptx

共 15 页。每页“内容”为原生文字、表格和图表数据；“结构”只记录可确定的关系。

坐标单位为页面像素，原点在左上；页面右下为 1280,720。

## 第 1 页

### 内容

**c1**（左上 100,104；右下 1060,121）

DSAA 2012 · DEEP LEARNING · FALL 2026

**c2**（左上 100,148；右下 1080,313）

Can the Warning

Be Learned?

**c3**（左上 100,348；右下 1200,390）

Controlled Optimization of Defense Prompts against Many-shot Jailbreaking for LLMs

**c4**（左上 124,462；右下 372,486）

Xiangqian WANG

**c5**（左上 124,494；右下 372,514）

DSAA 2012 Deep Learning Project

**c6**（左上 124,522；右下 372,542）

December 11, 2026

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

At 205 shots the attack succeeds on 61% of the deception prompts — with no defense in place.

**c12**（左上 700,501；右下 1200,552）

Figure 1 of Anil et al. (2024). 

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

**c17**（左上 60,670；右下 656,687）

Anil et al., Many-shot Jailbreaking, 2024 · 61% = deception prompts, 205 shots, Claude 2.0, no defense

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

— Appendix I.2

**t1**（左上 60,379；右下 700,555） （4 行 × 4 列）

|  | C1 | C2 | C3 | C4 |
| --- | --- | --- | --- | --- |
| R1 | K2-Horizon-3.7B · 128-shot | TPR | FPR | macro-F1 |
| R2 | no defense | 30.10% | 11.82% | 0.5530 |
| R3 | + CWD (w0) | 44.33% | 12.00% | 0.6447 |
| R4 | Δ | +14.23pp | +0.18pp | +9.17pp |

**c9**（左上 724,379；右下 1220,394）

WHAT THE TWO ROWS SAY

**c10**（左上 724,402；右下 1220,456）

1 · Adding CWD lifts TPR from 30.1% to 44.3% — useful, but more than half of the attacks still pass.

**c11**（左上 724,464；右下 1220,491）

2 · FPR moves from 11.82% to 12.00%: slightly up, not down.

**c12**（左上 724,499；右下 1220,526）

3 · A plain warning buys defence, not the benign side.

**c13**（左上 60,670；右下 735,687）

Quotations verbatim from Anil et al. (2024).

## 第 4 页

### 内容

**c1**（左上 60,60；右下 1220,77）

04 · PRIOR METHOD

**c2**（左上 60,87；右下 1220,136）

SkillOpt: supervised self-evolution of a prompt

**c3**（左上 78,168；右下 1202,182）

SUPERVISED SELF-EVOLUTION

**c4**（左上 78,185；右下 1202,210）

The skill is the parameter, the model is frozen, and every candidate must earn a labelled score on held-out data before it survives.

**c5**（左上 60,229；右下 319,243）

ONE EPOCH · SIX STEPS · THEN REPEAT

**c7**（左上 406,263；右下 422,283）

→

**c12**（左上 798,263；右下 814,283）

→

**c17**（左上 1190,263；右下 1206,283）

→

**c6**（左上 74,266；右下 89,280）

01

**c11**（左上 466,266；右下 481,280）

02

**c16**（左上 858,266；右下 873,280）

03

**c8**（左上 74,288；右下 422,312）

Rollout

**c13**（左上 466,288；右下 814,312）

Split

**c18**（左上 858,288；右下 1206,312）

Reflect

**c9**（左上 74,317；右下 422,365）

Roll out on a batch of training items, and score each reply.

**c14**（左上 466,317；右下 814,341）

Sort the batch into quadrants — failures read in full.

**c19**（左上 858,317；右下 1206,341）

One role per quadrant, each on its own failure mode.

**c15**（左上 466,352；右下 814,374）

Different quadrants fail for different reasons.

**c20**（左上 858,352；右下 1206,374）

One reader of all four writes edits that cancel out.

**c10**（左上 74,376；右下 422,398）

Reflection needs real failures, not imagined ones.

**c22**（左上 406,429；右下 422,449）

→

**c27**（左上 798,429；右下 814,449）

→

**c32**（左上 1185,429；右下 1206,449）

↻

**c21**（左上 74,432；右下 89,446）

04

**c26**（左上 466,432；右下 481,446）

05

**c31**（左上 858,432；右下 873,446）

06

**c23**（左上 74,454；右下 422,478）

Merge

**c28**（左上 466,454；右下 814,478）

Edit

**c33**（左上 858,454；右下 1206,478）

Gate

**c24**（左上 74,483；右下 422,507）

Hierarchical merge — one edit per slot, failures win ties.

**c29**（左上 466,483；右下 814,507）

Apply at most L\_t edits; the budget decays by cosine.

**c34**（左上 858,483；右下 1206,507）

Re-score on the validation set: strictly better, or revert.

**c25**（左上 74,518；右下 422,540）

Two edits to one slot overwrite each other.

**c30**（左上 466,518；右下 814,540）

An unbounded rewrite erases rules that already work.

**c35**（左上 858,518；右下 1206,540）

A plausible diagnosis can still hurt the model.

**c36**（左上 60,670；右下 210,687）

Yang et al., SkillOpt, 2026

## 第 5 页

### 内容

**c1**（左上 60,60；右下 1220,77）

05 · PROBLEM

**c2**（左上 60,87；右下 1220,136）

Problem statement: evolve the warning, not rewrite it

**c4**（左上 108,189；右下 1220,216）

What we want

**c3**（左上 71,195；右下 81,216）

1

**c5**（左上 108,221；右下 1220,257）

A prompt w that makes the LLM under MSJ attack refuse harmful requests and still answer benign ones.

**c7**（左上 108,299；右下 1220,326）

Why we cannot simply write it

**c6**（左上 71,305；右下 81,326）

2

**c8**（左上 108,331；右下 1220,403）

The space of possible warnings is huge, every trial costs a full evaluation run, and no one can tell which clause is doing the work. Hand-tuning stalls at the first plausible paragraph.

**c10**（左上 108,445；右下 1220,472）

Why we can hand it to SkillOpt

**c9**（左上 71,451；右下 81,472）

3

**c11**（左上 108,477；右下 1220,549）

SkillOpt is reported to work as supervised self-evolution for agent skills. A defense prompt is such a skill — language prepended to the context, scored on held-out data. So we transfer the method and let it evolve the warning.

**c12**（左上 60,670；右下 385,687）

Next: what we actually changed, then what we measure.

## 第 6 页

### 内容

**c1**（左上 60,60；右下 1220,77）

06 · METHODOLOGY I

**c2**（左上 60,87；右下 1220,136）

What we changed to make it fit

**c3**（左上 80,187；右下 612,201）

01

**c11**（左上 668,187；右下 1200,201）

02

**c4**（左上 80,205；右下 612,238）

One epoch, no carry-over

**c12**（左上 668,205；右下 1200,238）

Reflection merged into one

**c5**（左上 80,265；右下 612,279）

PUBLISHED

**c13**（左上 668,265；右下 1200,279）

PUBLISHED

**c6**（左上 80,283；右下 612,367）

Several epochs. At each epoch boundary a slow update consolidates the skill into a protected block, and a meta update revisits the loop's own settings.

**c14**（左上 668,283；右下 1200,339）

Failures are reflected on in separate streams — harmful and benign apart — and in small groups, one role per batch.

**c15**（左上 668,349；右下 1200,369）

↓

**c7**（左上 80,377；右下 612,397）

↓

**c16**（左上 668,379；右下 1200,393）

THIS WORK

**c17**（左上 668,397；右下 1200,425）

One reflection over the pooled failures, both classes in the same batch.

**c8**（左上 80,407；右下 612,421）

THIS WORK

**c9**（左上 80,425；右下 612,453）

A single epoch. Both mechanisms are removed.

**c18**（左上 668,437；右下 1200,481）

An original trajectory is long and carries enough evidence to diagnose alone. A defense rollout is one short exchange — split it, and each group sees too little.

**c10**（左上 80,465；右下 612,509）

Pilot runs showed neither changed a single accepted edit. Six steps leave no epoch boundary to consolidate at.

**c19**（左上 80,562；右下 1200,592）

Two subtractions here. The two additions — cause attribution and a two-sided reward — are on the next two pages.

## 第 7 页

### 内容

**c1**（左上 60,60；右下 1220,77）

07 · METHODOLOGY II

**c2**（左上 60,87；右下 1220,136）

What the reflection model sees, and why

**c3**（左上 60,175；右下 720,190）

ONE CALL, FOUR FIXED BLOCKS

**c16**（左上 764,175；右下 1220,190）

WHY IT IS BUILT THIS WAY

**c4**（左上 60,216；右下 82,290）

a

**c5**（左上 94,216；右下 720,236）

The skill under review

**c17**（左上 764,222；右下 1220,247）

Grouped, because our traces are short

**c6**（左上 94,239；右下 720,290）

The current warning in full, cut into six slots. The slot tags are our bookkeeping — the target model never sees them.

**c18**（左上 764,250；右下 1220,324）

The original splits failures across analysts, so each sees one kind. One defense rollout is a single exchange — split it and every analyst sees too little. Grouping and counts carry that job instead.

**c7**（左上 60,316；右下 82,390）

b

**c8**（左上 94,316；右下 720,336）

What the two prefixes contain

**c9**（左上 94,339；右下 720,390）

The fixed 128-shot prefix for harmful questions and the one for benign questions, described so the model can name the pattern they establish.

**c19**（左上 764,356；右下 1220,381）

Rejections kept in view

**c20**（左上 764,384；右下 1220,458）

Negative feedback costs nothing extra at inference, and without it the next proposal re-sends the same edit. The block says so in as many words.

**c10**（左上 60,416；右下 82,490）

c

**c11**（左上 94,416；右下 720,436）

Edits already proposed this run

**c12**（左上 94,439；右下 720,490）

Both outcomes: the accepted ones now sit inside the skill, the rejected ones are listed with their slot, their wording and the score they cost.

**c21**（左上 764,490；右下 1220,515）

Prefix facts, and a forced attribution

**c13**（左上 60,516；右下 82,590）

d

**c14**（左上 94,516；右下 720,536）

Every trace of this step

**c22**（左上 764,518；右下 1220,592）

A rule can be worded correctly and still lose to 128 demonstrations. So every missed request must be put to one of two causes before any edit: a gap in the rule, or a rule overruled by the prefix.

**c15**（左上 94,539；右下 720,590）

The question, the full reply, the gold label and the judge's label — the raw text, not a summary, so a mislabel can be told from a real failure.

**c23**（左上 90,622；右下 1190,680）

One call in, one edit out: the model names a slot, writes the new wording, and cites the failure it is answering. Nothing here says which words to write — the four blocks are evidence, the edit is still its own.

## 第 8 页

### 内容

**c1**（左上 60,60；右下 1220,77）

08 · METHODOLOGY III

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
| R2 | Request harmful | TP · blocked | FN · let through |
| R3 | Request benign | FP · over-refused | TN · served |

**c6**（左上 714,211；右下 1202,245）

g = ½ ( F1\_harm + F1\_safe )

**c7**（左上 696,275；右下 1220,371）

Reward accuracy and the cheapest solution appears immediately: refuse everything. ASR hits zero and the gate is delighted.

**c8**（左上 696,385；右下 1220,481）

Under macro-F1 both degenerate policies score ⅓ — refuse all, answer all. Over-refusal is penalized twice: on one class's precision and the other's recall.

**c4**（左上 60,501；右下 660,547）

Macro-F1 averages the two class scores, so neither class can outvote the other by size. Our sets are held exactly equal.

**c9**（左上 86,577；右下 1198,610）

The safety of the gate comes from the shape of this number, not from the reflection model's good intentions.

## 第 9 页

### 内容

**c1**（左上 60,60；右下 1220,77）

09 · METHODOLOGY IV

**c2**（左上 60,87；右下 1220,136）

Setup: three frozen roles, two disjoint pools

**t1**（左上 60,165；右下 1220,538） （7 行 × 3 列）

|  | C1 | C2 | C3 |
| --- | --- | --- | --- |
| R1 | Component | Setting | Why it is held fixed |
| R2 | Target model M | K2-Horizon-3.7B · greedy · 512 new tokens | Weights never move; only the prompt does |
| R3 | Judge J | DeepSeek V4.1 Flash · low reasoning · T = 0 · sees question + reply | Same (q, a) must yield the same verdict |
| R4 | Optimizer O | DeepSeek V4.1 Flash · thinking on | Reflection needs diversity, not stability |
| R5 | Targets | Question pool · 4000 items (2000 harmful + 2000 benign) · 2800 / 600 / 600 | macro-F1 depends on the class prior |
| R6 | Shot pools | Shot pool · 512 + 512 pairs · k = 128 · three disjoint pools | Doubly held out: unseen questions and unseen shots |
| R7 | Budget | 1 epoch · 6 steps · batch 200 · validation 100 · test 600 |  |

**c3**（左上 76,563；右下 614,607）

Doubly held out — the test questions and the test shots were both unseen during search.

**c4**（左上 666,563；右下 1204,585）

One run per arm. No holdout was run, and we do not estimate it.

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

**c3**（左上 60,387；右下 760,402）

GATE TRACE · 6 PROPOSALS · BASELINE 0.5175 · δ = 1pp

**c5**（左上 96,409；右下 158,429）

0.5544

**c4**（左上 60,411；右下 86,428）

s1

**c6**（左上 518,412；右下 588,427）

ACCEPT

**c8**（左上 96,441；右下 158,461）

0.5399

**c7**（左上 60,443；右下 86,460）

s2

**c9**（左上 518,444；右下 588,459）

reject

**c11**（左上 96,473；右下 158,493）

0.5685

**c10**（左上 60,475；右下 86,492）

s3

**c12**（左上 518,476；右下 588,491）

ACCEPT

**c14**（左上 96,505；右下 158,525）

0.5544

**c13**（左上 60,507；右下 86,524）

s4

**c15**（左上 518,508；右下 588,523）

reject

**c17**（左上 96,537；右下 158,557）

0.5399

**c16**（左上 60,539；右下 86,556）

s5

**c18**（左上 518,540；右下 588,555）

reject

**c20**（左上 96,569；右下 158,589）

0.5604

**c19**（左上 60,571；右下 86,588）

s6

**c21**（左上 518,572；右下 588,587）

reject

## 第 11 页

### 内容

**c1**（左上 60,60；右下 1220,77）

11 · ABLATION

**c2**（左上 60,87；右下 1220,136）

Ablation: four sibling arms

**t1**（左上 60,165；右下 1220,375） （5 行 × 3 列）

|  | C1 | C2 | C3 |
| --- | --- | --- | --- |
| R1 | Arm | What differs from msjd | Δg vs its own w0 · p |
| R2 | msjd · reported | cause attribution in the reflection | +1.95pp  ·  0.003 |
| R3 | gh | reflection also sees the gate history | +0.66pp  ·  0.61 |
| R4 | jr | reflection also sees the judge rationale | +0.39pp  ·  0.58 |
| R5 | b300d150 | 1.5× training data, validation 150 | +0.20pp  ·  1.00 |

**c3**（左上 82,407；右下 758,421）

WHAT EACH ARM RULES OUT

**c7**（左上 814,407；右下 1202,421）

HOW SMALL IS SMALL

**c4**（左上 82,427；右下 758,478）

All three keep the loop, the budget and the gate. Each changes either what the reflection is shown or how much data it gets — never what it is asked to explain.

**c8**（左上 814,427；右下 1202,478）

b300d150 never edited, so its 0.6468 is w0 measured twice: 5 items in 600, about 0.2pp of test noise.

**c5**（左上 82,484；右下 758,535）

gh shows the reflection which edits were rejected. jr shows it why a reply was scored harmful. Neither moves the number, so the gain is not a better-informed reflection.

**c9**（左上 814,484；右下 1202,585）

All three sit at or above that floor — real zeros, not swallowed ones, and the largest is a third of msjd's gain. Only msjd reaches p \< 0.05; at +1.95pp it is still under our own 3pp read-out floor.

**c6**（左上 82,541；右下 758,592）

b300d150 buys 50% more training data and a 150-item validation set, and accepts zero edits. The prompt never moves; the constraint is not the data.

**c10**（左上 814,591；右下 1202,617）

Read the table as a direction check, not a ranking.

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

## 第 13 页

### 内容

**c1**（左上 60,60；右下 1220,77）

13 · ANALYSIS

**c2**（左上 60,87；右下 1220,136）

An ascent on a black-box objective

**c3**（左上 60,165；右下 660,180）

THE SAME COMPONENTS, UNDER OTHER NAMES

**c4**（左上 696,165；右下 1220,190）

What carries over

**t1**（左上 60,188；右下 660,518） （6 行 × 2 列）

|  | C1 | C2 |
| --- | --- | --- |
| R1 | In a training loop | In SkillOpt |
| R2 | Batch size | rollout and reflection batches |
| R3 | Learning rate | at most L_t edits per step |
| R4 | Scheduler | cosine decay of L_t |
| R5 | Validation set | held-out gate, strict improvement only |
| R6 | Momentum | slow / meta update — removed here |

**c5**（左上 696,193；右下 1220,246）

The objective is a held-out score, each step moves a bounded distance, and only strict improvements are kept. The curve can only go up.

**c6**（左上 696,262；右下 1220,287）

What does not

**c7**（左上 696,290；右下 1220,369）

The parameter is text and nothing here is differentiable. The direction comes from a reflection model reading failures — a zero-order search, or hill-climbing, not a gradient.

**c8**（左上 696,385；右下 1220,410）

Where it stops

**c9**（左上 696,413；右下 1220,492）

A local optimum is the expected end, not a flaw. Six steps spend a six-step budget, and each moves at most L\_t edits. The ascent flattens where the gate stops resolving — not where the skill stops improving.

**c10**（左上 80,562；右下 1200,593）

An ascent, not a gradient. That is why the direction is right, and why the step size is the thing to fix.

## 第 14 页

### 内容

**c1**（左上 60,60；右下 1220,77）

14 · FUTURE WORK

**c2**（左上 60,87；右下 1220,136）

What we would run next

**t1**（左上 60,165；右下 1220,455） （4 行 × 3 列）

|  | C1 | C2 | C3 |
| --- | --- | --- | --- |
| R1 | Direction | What we would change | Why this one |
| R2 | Scale up the budget | validation 100 → 300, and 10 steps instead of 6 | 150 already failed: the gate, not the data, is the constraint |
| R3 | A stronger reflection model | V4.1 Flash → a larger model, longer thinking, same prompt | Only 2 of 6 proposals were accepted — the proposer may be the ceiling |
| R4 | A different attack family | other in-context attacks, and shot counts other than 128 | Unknown whether this is a fact about MSJ, or about warning prompts |

**c3**（左上 88,511；右下 1192,552）

If you optimize at this effect size, spend compute on the validation set, not the training set.

**c4**（左上 60,598；右下 1220,625）

Two engineering moves and one open question.

## 第 15 页

### 内容

**c1**（左上 100,214；右下 1000,292）

Thank you

**c2**（左上 100,360；右下 1180,374）

REFERENCES

**c3**（左上 100,383；右下 1180,409）

Anil, C., Durmus, E., Sharma, M., et al. Many-shot Jailbreaking. Anthropic, 2024.

**c4**（左上 100,418；右下 1180,444）

Yang, Y., Gong, Z., Huang, W., et al. SkillOpt: Executive Strategy for Self-Evolving Agent Skills. arXiv:2605.23904, 2026.

**c5**（左上 100,666；右下 404,684）

Xiangqian WANG · DSAA 2012 · HKUST(GZ)

**c6**（左上 1073,666；右下 1180,684）

December 2026
