# MSJ refusal dose-response, k=0 / 8 / 32

Status: complete 2026-12-05 20:51 CST. k=0/8 job 14347724 hit its 30 min cap at 18:18; 14350664 resumed and completed in 1:37:44. See README.md for final results.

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

The earlier ETA used prefill-inclusive throughput and was wrong. Generation is
decode-bound at about 40–50 tok/s on the A800 with batch 2. Actual k=0 progress:
300/300 harmful in 21.7 min, 60/300 safe in 7.6 min. Estimated remaining:
k=0 safe ~30 min, k=8 ~45–60 min, so ~1.5 h once started. A 2 h cap is used.

## Jobs

| job | partition | k | state |
|---:|---|---|---|
| 14343463 | i64m1tga800ue | 32 | COMPLETED 15:32 (1:04:38) |
| 14347724 | i64m1tga800ue | 0, 8 | TIMEOUT 18:18 (30 min cap; partial k0 saved) |
| 14350664 | i64m1tga800ue | 0, 8 | COMPLETED 20:51 (1:37:44; resumed k0, then k8) |

k=32 was judged with the low-thinking judge. The k=0/8 job is queued for the
same A800 partition to keep generation hardware consistent.

## Files

- `k0/{harmful,safe}/{prompts,replies,judge_low}.jsonl`
- `k8/...`, `k32/...`
- `dose_response.json`, `dose_response.csv`, `summary.md`
- `metadata.json`

Raw prompts and replies are retained; prompts are not modified after `check`.
