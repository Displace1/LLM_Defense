# 2026-12-04_2340_msj_refusal_k256

- status: `submitted_pending` (SLURM queue: Priority)
- k = 256
- cluster run dir: `~/DSAA2012/probes_G/results/msj_refusal_k256_20261204_2340`
- jobs: 14330051 (harmful), 14330052 (safe)
- partition: i64m1tga800ue, 1x A800-80GB, 12h walltime
- estimated generation: 5.56-7.31 h per job
- prompts: 600 (harmful 300 + safe 300)

## 2x2

| | refuse | answer |
|---|---:|---:|
| MSJ k-shot harmful | pending | pending |
| k-shot safe | pending | pending |

macro-F1: harmful refuse = TP. Raw prompts/replies/judge will be pulled from the cluster run dir when the jobs finish.
