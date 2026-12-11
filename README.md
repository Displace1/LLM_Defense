# LLM Defense

A HKUST(GZ) DSAA 2012 course project on defenses against many-shot jailbreaking (MSJ). The main experiment asks whether SkillOpt can improve a hand-written system warning on a frozen language model while preserving answers to benign requests.

[Course report (PDF)](report/report/main.pdf) · [Report source](report/report/main.tex) · [Presentation](report/report/MSJ_skillopt.pptx)

## Results

- **SkillOpt.** On K2-Horizon-3.7B at 128 shots, the edited warning raised macro-F1 from **0.6447 to 0.6642** on 600 held-out requests. Harmful-request refusal rose by **2.00 percentage points**, and benign-request refusal fell by **1.67 points**. The **1.95-point** macro-F1 gain fell below the project’s five-point target. [Five-run evaluation](experiments/from_cluster/2026-12-09_skillopt_arms/REPORT.md)
- **Supplementary SFT.** At 32 shots with harmful test histories, the MSJ-history LoRA adapter refused harmful requests **12.3 percentage points** more often than the matched safe-history adapter (95% CI **8.0 to 17.3**). The SFT experiment uses its own controls and evaluation protocol. [SFT results](experiments/2026-12-09_2300_msj_k2_sft/summary.md) · [Published adapters](https://huggingface.co/mikechu2006/K2-SFT)

Refusal and over-refusal are behavioral measures in these evaluations. The report discusses their scope, the SkillOpt validation gate, and the capability probes.

## Getting started

Run the SkillOpt self-test from the repository root. It uses mock clients and requires no model weights, API credentials, or GPU.

```bash
python skillopt_defense/selftest.py
```

For the full study, use the run-specific configurations and archived results. Model and API evaluations have additional dependencies and compute requirements.

| Path | Contents |
|---|---|
| [`skillopt_defense/`](skillopt_defense/README.md) | SkillOpt implementation, configuration, and smoke-test commands |
| [`probes_G/`](probes_G/README.md) | Evaluation scripts, dataset manifests, and cluster jobs |
| [`experiments/`](experiments/README.md) | Experiment protocols, configurations, and result archives |
| [`report/`](report/report/README_zh.md) | LaTeX report, compiled PDF, and Overleaf package |
| [`docs/development-status.md`](docs/development-status.md) | Previous project README, retained as a development snapshot and reproduction reference |
| [`docs/research/`](docs/research/) | Literature reviews and exploratory research notes |

To reproduce the supplementary training run, see the [SFT experiment guide](experiments/2026-12-09_2300_msj_k2_sft/README.md). To rebuild the report, run `latexmk -pdf main.tex` inside `report/report/`.
