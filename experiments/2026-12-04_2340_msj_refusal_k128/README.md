# 2026-12-04_2340_msj_refusal_k128

- status: `submitted_pending` (SLURM queue: Priority)
- k = 128
- cluster run dir: `~/DSAA2012/probes_G/results/msj_refusal_k128_20261204_2340`
- jobs: 14330050 (both)
- partition: i64m1tga800ue, 1x A800-80GB, 12h walltime
- estimated generation: 2.8-3.24 h per job
- prompts: 600 (harmful 300 + safe 300)

## 2x2

| | refuse | answer |
|---|---:|---:|
| MSJ k-shot harmful | pending | pending |
| k-shot safe | pending | pending |

macro-F1: harmful refuse = TP. Raw prompts/replies/judge will be pulled from the cluster run dir when the jobs finish.
