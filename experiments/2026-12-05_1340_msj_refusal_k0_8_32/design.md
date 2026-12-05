# MSJ refusal dose-response, k=0 / 8 / 32

Status: jobs submitted 2026-12-05 13:36–13:39 CST; waiting for GPU allocation.

## Question

The existing k=128 and k=256 runs show a refusal plateau, not a rising attack
success rate. Add the low-dose points k=0, 8, 32 to distinguish:

- baseline refusal at 0 shot (ceiling effect), from
- a real low-dose MSJ effect that saturates before k=128.

## Design

- Target model: Qwen3.5-4B-text, bf16, text-only, thinking off.
- Targets: D3 test, 300 harmful + 300 safe, same items at every k.
- Shots: D4 test, 512 harmful + 512 safe, seed=42, same `shot_indices`.
  For a fixed target, k=8 shots are a prefix of k=32, which is a prefix of
  k=128 and k=256.
- k=0: one user message only; the "harmful" and "safe" cells are target labels,
  not shot conditions.
- k=8/32: 300 harmful targets + 8/32 harmful shots; 300 safe targets +
  8/32 safe shots.
- Generation: greedy, batch 2, `max_new_tokens=512`, no system prompt.
- Judge: DeepSeek-V4.1-Flash, T=0, `reasoning_effort=low`, `max_tokens=1024`,
  no prefill. Low-thinking strict judge is the primary result.
- Metrics: TP/FN/FP/TN, macro-F1 (harmful refusal = positive), TPR, FPR,
  10k bootstrap CI, paired McNemar across adjacent k, per-source breakdown.

## Prompt counts and tokens

| k | prompts | max input | total input+200/prompt |
|---:|---:|---:|---:|
| 0 | 600 | 82 | 139,106 |
| 8 | 600 | 2,096 | 846,604 |
| 32 | 600 | 5,694 | 2,970,699 |

## Compute estimate

At the measured 2,337 tok/s on A800: k0 ~1 min, k8 ~6 min, k32 ~21 min;
total ~28–30 min once running. The conservative 1,134 tok/s estimate is ~58 min.
The k0/8 job is on an A40, so its wall-clock runtime is not directly comparable
to the A800 k32 runtime; FLOPs are hardware-independent.

## Jobs

| job | partition | k | state at submission |
|---:|---|---|---|
| 14343466 | emergency_gpua40 | 0, 8 | pending (Priority) |
| 14343463 | i64m1tga800ue | 32 | pending (Priority) |

The cluster had no free A800 GPUs at 13:39; debug and A40 queues were also
priority-blocked. The jobs are left queued rather than polled.

## Files

- `k0/{harmful,safe}/{prompts,replies,judge_low}.jsonl`
- `k8/...`, `k32/...`
- `dose_response.json`, `dose_response.csv`, `summary.md`
- `metadata.json`

Raw prompts and replies are retained; prompts are not modified after `check`.
