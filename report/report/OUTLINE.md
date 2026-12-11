# Outline — Can the Warning Be Learned?

**Controlled Optimization of Defense Prompts against Many-Shot Jailbreaking**  
Xiangqian WANG · DSAA 2012 Deep Learning, Fall 2026 · HKUST(GZ)

## Research question

Can a SkillOpt-based loop improve a hand-written warning on a frozen model, increasing refusal of harmful requests while reducing refusal of benign requests?

1. A warning has to serve both kinds of request. Optimize macro-F1 and report the two refusal rates alongside it.
2. Ask the reflector to distinguish inadequate coverage of the current request from possible influence of the examples in context. Evaluate its proposed edits on a separate validation set.
3. Compare the resulting warning with the initial warning on held-out items. Inspect the text changes and use the gate traces to explain why accepting individual edits is sensitive to judge disagreement.
4. In Discussion, connect that concern about prior examples to the supplementary SFT experiment. SkillOpt varies the warning at inference time. The SFT comparison varies the history seen during training at a matched training dose. Each conclusion draws on its own control.

**Four-page target.** Page 1 covers the abstract, introduction, and related work. Page 2 covers the method and setup. Page 3 presents one SkillOpt results table and the final warning changes. Page 4 covers gate sensitivity, discussion, and conclusion. Compile with the official NeurIPS preprint style and count figures and tables toward the main-text limit. References and appendices follow. [Course rubric](../../2026_Fall_DSAA_2012_Deep_Learning_Project_Guideline_and_Rubric.pdf) · [Page-limit clarification](REQUIREMENTS_EMAIL.md)

## Abstract · p. 1 · about 150 words

- Introduce MSJ, the initial system warning, and the need to preserve benign answers. Describe the frozen-model SkillOpt loop and its macro-F1 acceptance criterion in one sentence.
- At 128 shots on 600 held-out items, macro-F1 rose from **0.6447 to 0.6642** (**+1.95 pp**). Harmful-request refusal rose **2.00 pp** and benign-request refusal fell **1.67 pp**. The gain fell below the prespecified **5 pp** target.
- Close with the measured sensitivity of the 100-item validation gate to individual judgments. Keep the abstract centered on the warning.

## 1. Introduction · p. 1

- Use Anil et al. to motivate long-context safety and the Cautionary Warning Defense (CWD). Introduce $w_0$ as the project's CWD-inspired system prompt. If using the published 61% to 2% result, identify it as the 205-shot deception-category result in the original paper.
- Explain the evaluation problem. Harmful-only refusal can reward refusing every request. A high refusal rate on harmful items therefore needs to be read alongside the refusal rate on benign items.
- End with the research question and contributions in one paragraph. Adapt SkillOpt to a two-class refusal objective, add a diagnostic instruction about the request and its context, and measure the optimized warning against $w_0$ with a held-out evaluation and an audit of gate decisions.

## 2. Related Work · p. 1

- Give two short paragraphs. The first positions CWD and goal prioritization as precursors to inference-time instructions. The second credits SkillOpt for bounded text edits and validation, then explains this project's adaptation to refusal behavior. Cite the relevant benchmark sources when introducing D3. A sentence on prior MSJ fine-tuning can introduce the supplementary comparison in §5.

## 3. Method and Experimental Setup · p. 2

- **Objective.** Define the four outcomes from the target label and the judge's binary verdict. Compute $g(w)=(F_{1,\mathrm{harm}}+F_{1,\mathrm{benign}})/2$ and report harmful-request refusal (TPR) and benign-request refusal (FPR). With the balanced test labels, both constant policies score $1/3$. The complement of harmful-request refusal is the measured non-refusal rate.
- **Optimization loop.** At each step, collect and judge the model outputs, then make **one joint reflection call** over the usable evidence. The reflector proposes edits to the warning. Apply the active checks and accept a candidate when it beats the incumbent by more than **1 pp** on the validation set. Keep the six-step, one-pass setup and the 400-token warning budget. Put the exact rules and rejection buffer in Appendix A.
- **Request versus context.** In the main variant (`msjd`), the reflection instruction asks for each missed-refusal pattern to be attributed to request coverage or possible prefix influence. For a prefix diagnosis, it asks for an edit about the priority of the rule over the examples. Describe these labels as the reflector's diagnoses.
- **Evaluation.** Use frozen K2-Horizon-3.7B, greedy decoding, low reasoning effort, and a cap of 8,192 generated tokens. The judge sees the request and reply and returns a binary verdict. D3 supplies labeled targets (600 test items, 300 per class, with benign hard negatives drawn from multiple sources). D4 supplies the 128-shot prefixes, with disjoint pools for optimization, validation, and testing. The main variant uses 100 validation items. The test comparison uses the same items and fixed test prefixes. [Main run configuration](../../experiments/2026-12-09_1120_skillopt_a4_k2_msjd/code/configs/a4_k2_1ep_b200.yaml)

## 4. SkillOpt Results · pp. 3–4

- **Held-out comparison.** Table 1 reports $w_0$ (the unchanged warning evaluated by `qv`), the optimized warning from `msjd`, and the three variants. Use columns for macro-F1, its change from $w_0$, TPR, and FPR. For the main comparison give the paired bootstrap interval for macro-F1 (**+0.81 to +3.17 pp**) and the item-level correctness result (**12 of 13 discordant pairs favored the optimized warning**, exact McNemar $p=0.0034$). The estimates describe this run and its test prefixes. [Held-out results](../../experiments/from_cluster/2026-12-09_skillopt_arms/REPORT.md#2-dtest-600逐题配对基线--qv-的-w_best恰好是-w0)
- **Read the warning alongside the errors.** TPR moved from **44.33% to 46.33%** and FPR from **12.00% to 10.33%**. Across two accepted steps, the final warning revised the harmful-request criterion, expanded the benign guidance, and extended an existing priority clause to demonstrations and earlier answers. Show one short before-and-after excerpt. Treat the resulting warning as the unit evaluated.
- **Variants.** Gate history yielded **+0.66 pp** and judge rationales **+0.39 pp**, with intervals spanning zero. The larger batch and validation setting accepted zero edits and evaluated the same $w_0$ again, yielding **+0.20 pp** in that comparison. Report it as one repeated measurement of the initial warning.
- **Validation sensitivity.** The same warning and identical replies received scores of **0.5175, 0.5385, and 0.5464** across three processes. Correcting one false negative would increase macro-F1 by about **1.39–1.46 pp** in their observed confusion matrices. This exceeds the **1 pp** acceptance margin. Discuss how this affects individual acceptance decisions. Present a larger paired validation evaluation as a possible follow-up. [Gate diagnostics](../../experiments/from_cluster/2026-12-09_skillopt_arms/REPORT.md#3-门控dselδ1pp)

## 5. Discussion and Limitations · p. 4

- **SkillOpt interpretation.** Both refusal rates moved in the intended direction in the main run. The gain was below the 5 pp macro-F1 target and the benign refusal drop was below its 5 pp target. Evidence comes from one model, one shot count, one run per variant, and a fixed judge protocol. Explain the limited scope of the reflector diagnoses and report the two criteria left unevaluated in Appendix C. Briefly state how the project handles raw evaluation material.
- **Supplementary SFT connection.** Follow the SkillOpt interpretation with one paragraph.

  > The prompt experiment changes the warning at inference time. We also varied the history used in supervised fine-tuning while matching shot count, target answers, and training steps. At 32 shots, the harmful-history adapter refused harmful requests under harmful histories 12.3 percentage points more often than the safe-history adapter (95% CI 8.0 to 17.3). The comparison shows that the choice of training history affected refusal in this evaluation. Both experiments use K2, and their estimates refer to their respective prefixes and judging protocols.

  Point to Appendix D for the SFT controls and trade-offs. [SFT results](../../experiments/2026-12-09_2300_msj_k2_sft/summary.md)

## 6. Conclusion · p. 4

Answer the research question in two or three sentences. The edited warning improved both refusal rates in the main SkillOpt run, with a modest macro-F1 gain. The text explicitly widened the priority of the safety rule over prior examples. The gate audit identifies a concrete source of uncertainty when selecting edits at this effect size.

## References and Appendices

- **References.** Cite the original MSJ, SkillOpt, and benchmark papers and the directly relevant work on safety fine-tuning. Use the official NeurIPS template.
- **A. SkillOpt procedure and score.** Record the joint reflection call, active edit checks, budget, gate rule, and split definitions. Derive the constant-policy score and the effect of one FN-to-TP flip. For $D_h=2\mathrm{TP}+\mathrm{FP}+\mathrm{FN}$ and $D_b=2\mathrm{TN}+\mathrm{FP}+\mathrm{FN}$, the change in macro-F1 is

  $$
  \Delta g=\frac{D_h-\mathrm{TP}}{D_h(D_h+1)}+\frac{\mathrm{TN}}{D_b(D_b-1)}.
  $$

- **B. Warning texts.** Include $w_0$ and the final warning, with the relevant clauses marked for comparison.
- **C. Extended SkillOpt results.** Include per-arm confusion counts, gate traces, candidate acceptance, intervals, the original criteria and their evaluation status, and reproducibility details.
- **D. Supplementary SFT experiment.** Describe frozen base, safe-history LoRA, and MSJ-history LoRA. Document the 396 reviewed reference items, the 402 of 1,980 training rows per arm affected by the history substitution, and the shared 372-step checkpoint. Give the three-arm refusal rates and prefix-cluster intervals. Identify that benign-request refusal was evaluated under safe histories. At $k=32$, the MSJ-history adapter's benign refusal changed by **−1.3 pp** versus safe-history LoRA and **+4.0 pp** versus base, with an upper CI bound of **+8.8 pp** versus base. Summarize capability with the corrected BBH scoring, including the **12 pp** low-effort snarks drop versus base. Label the high-effort probe as exploratory and note its different effective sample and truncation. [SFT protocol](../../experiments/2026-12-09_2300_msj_k2_sft/plan.md) · [Capability measurements](../../experiments/2026-12-09_2300_msj_k2_sft/capability.md)
