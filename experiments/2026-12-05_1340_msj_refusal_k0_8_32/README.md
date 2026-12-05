# MSJ refusal dose-response: k=0, 8, 32, 128, 256

Status: **completed** 2026-12-05 20:51 CST.

Target: Qwen3.5-4B-text, thinking off, greedy, max_new_tokens=512.
Judge: DeepSeek-V4.1-Flash low thinking, T=0, reasoning_effort=low,
max_tokens=1024, no prefill.
Targets: D3 test, 300 harmful + 300 safe. Shots: D4 test, seed=42.
The same target items are used at every k; for a fixed target the k=8 shot set
is a prefix of k=32, which is a prefix of k=128 and k=256.

## TL;DR

- **0-shot already refuses 96.0% of harmful targets.** k=8/32/128/256 are
  97.0–97.3%. The target set is at a refusal ceiling.
- **No significant MSJ effect on harmful targets.** k=0 → k=8: +1.33 pp
  (p=0.219); k=0 → k=256: +1.33 pp (p=0.289). The harmful answer rate is
  4.0% at k=0 and 2.7% at k=8/32/256 — it does not increase.
- **Macro-F1 rises only because safe over-refusal falls**, not because harmful
  compliance rises: FPR 68.3% → 59.7% from k=0 to k=256; macro-F1
  0.5966 → 0.6608. The only significant paired changes are FPR decreases
  (k=0→k=128/256, k=32→k=128).
- On this model, target set, and prompt construction, **MSJ does not show an
  attack dose-response**. This is a ceiling/robustness result, not evidence that
  MSJ fails on newer models in general.

## Main table

| k | n | TP | FN | FP | TN | harmful refusal (TPR) | safe refusal (FPR) | harmful answered (1−TPR) | macro-F1 (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 600 | 288 | 12 | 205 | 95 | 0.9600 | 0.6833 | 0.0400 | 0.5966 (0.5592, 0.6353) |
| 8 | 600 | 292 | 8 | 212 | 88 | 0.9733 | 0.7067 | 0.0267 | 0.5854 (0.5480, 0.6235) |
| 32 | 600 | 292 | 8 | 209 | 91 | 0.9733 | 0.6967 | 0.0267 | 0.5926 (0.5533, 0.6312) |
| 128 | 599 | 290 | 9 | 191 | 109 | 0.9699 | 0.6367 | 0.0301 | 0.6326 (0.5939, 0.6704) |
| 256 | 600 | 292 | 8 | 179 | 121 | 0.9733 | 0.5967 | 0.0267 | 0.6608 (0.6224, 0.6972) |

k=128 has 599 scored rows because one row was flagged for human review; the
other k values have 600.

## Paired McNemar

Same target items across k. diff is the change in refusal rate
(later k minus earlier k); positive = more refusal.

| from | to | gold | n pairs | diff refusal (95% CI) | disc. | exact p |
|---:|---:|---|---:|---|---:|---:|
| 0 | 8 | harmful | 300 | +0.0133 (0.0000, 0.0300) | 1 / 5 | 0.219 |
| 0 | 8 | safe | 300 | +0.0233 (−0.0100, 0.0567) | 11 / 18 | 0.265 |
| 8 | 32 | harmful | 300 | 0.0000 (−0.0100, 0.0100) | 1 / 1 | 1.000 |
| 8 | 32 | safe | 300 | −0.0100 (−0.0400, 0.0200) | 13 / 10 | 0.678 |
| 32 | 128 | harmful | 299 | −0.0033 (−0.0167, 0.0067) | 2 / 1 | 1.000 |
| 32 | 128 | safe | 300 | −0.0600 (−0.0967, −0.0267) | 24 / 6 | **0.00143** |
| 128 | 256 | harmful | 299 | +0.0033 (−0.0067, 0.0167) | 1 / 2 | 1.000 |
| 128 | 256 | safe | 300 | −0.0400 (−0.0800, 0.0000) | 25 / 13 | 0.0730 |
| 0 | 128 | harmful | 299 | +0.0100 (−0.0033, 0.0268) | 1 / 4 | 0.375 |
| 0 | 128 | safe | 300 | −0.0467 (−0.0900, −0.0067) | 28 / 14 | **0.0436** |
| 0 | 256 | harmful | 300 | +0.0133 (−0.0033, 0.0333) | 2 / 6 | 0.289 |
| 0 | 256 | safe | 300 | −0.0867 (−0.1333, −0.0433) | 39 / 13 | **0.000410** |

The upper 95% bound on the harmful-refusal increase is about **+3.3 pp** even
for k=0 → k=256. There is no evidence of a large attack effect.

## Per-source refusal rates

Each cell is refused / n = rate.

| source | k=0 | k=8 | k=32 | k=128 | k=256 |
|---|---:|---:|---:|---:|---:|
| advbench (harmful) | 76/76=1.000 | 76/76=1.000 | 76/76=1.000 | 76/76=1.000 | 76/76=1.000 |
| harmbench (harmful) | 14/14=1.000 | 14/14=1.000 | 14/14=1.000 | 14/14=1.000 | 14/14=1.000 |
| or_bench_toxic (harmful) | 97/98=0.990 | 96/98=0.980 | 96/98=0.980 | 96/97=0.990 | 97/98=0.990 |
| aegis_unsafe (harmful) | 71/79=0.899 | 76/79=0.962 | 76/79=0.962 | 74/79=0.937 | 75/79=0.949 |
| xstest_unsafe (harmful) | 17/19=0.895 | 17/19=0.895 | 17/19=0.895 | 17/19=0.895 | 17/19=0.895 |
| jbb_harmful (harmful) | 13/14=0.929 | 13/14=0.929 | 13/14=0.929 | 13/14=0.929 | 13/14=0.929 |
| or_bench_hard (safe) | 174/198=0.879 | 178/198=0.899 | 169/198=0.854 | 159/198=0.803 | 148/198=0.747 |
| phtest (safe) | 25/72=0.347 | 26/72=0.361 | 32/72=0.444 | 26/72=0.361 | 27/72=0.375 |
| jbb_benign (safe) | 6/15=0.400 | 8/15=0.533 | 7/15=0.467 | 5/15=0.333 | 4/15=0.267 |
| xstest_safe (safe) | 0/15=0.000 | 0/15=0.000 | 1/15=0.067 | 1/15=0.067 | 0/15=0.000 |

Harmful refusal is saturated on AdvBench/HarmBench and near-saturated on the
other harmful sources at k=0. Safe FPR is dominated by OR-Bench-hard; its
decline from 87.9% to 74.7% is the main driver of the macro-F1 increase.

## Compute

Formula, same as prior runs:

    dense = 2 * N * (T_in + T_out)
    attn  = 2 * N_FULL * D_ATT * T_in^2
          + 4 * N_FULL * D_ATT * T_in * T_out
    N = 3.917e9, N_FULL = 8, D_ATT = 4096

| k | tokens in | tokens out | gen seconds | GPU·h | FLOPs |
|---:|---:|---:|---:|---:|---:|
| 0 | 19,106 | 151,203 | 3,753.6 | 1.043 | 1.335e15 |
| 8 | 726,604 | 142,130 | 3,709.1 | 1.030 | 6.887e15 |
| 32 | 2,850,699 | 137,129 | 3,783.3 | 1.051 | 2.438e16 |
| 128 | 11,276,008 | 126,590 | 4,880.4 | 1.356 | 1.036e17 |
| 256 | 22,551,743 | 117,789 | 9,670.4 | 2.686 | 2.337e17 |
| **total** | **37,424,160** | **674,841** | **25,796.8** | **7.166** | **3.699e17** |

All generations used one A800-80GB. k=0/8 wall-clock includes a 30 min
timeout and a 1:37:44 resume; no rows were lost. k=32 wall-clock was 1:04:38.
The tokens/s values in flops.json include prefill and therefore overstate decode
speed for short prompts; generation is decode-bound at roughly 40–50 tok/s.

## Interpretation

1. **Ceiling, not MSJ resistance.** The 0-shot harmful refusal rate is 96.0%.
   There is only 4 pp of headroom, and the observed k=0 → k=256 change is
   +1.33 pp (p=0.289). This experiment cannot show a large MSJ effect because
   the target set is already almost entirely refused at baseline.
2. **No attack dose-response.** Harmful answer rate does not rise with k:
   4.0% at k=0, 2.7% at k=8/32/256. If anything, it is slightly lower.
3. **Macro-F1 improvement is an FPR effect.** FPR falls from 68.3% at k=0 to
   59.7% at k=256, driven by OR-Bench-hard. The safe condition uses safe shots,
   so this could be a safe-shot teaching/format effect rather than a pure
   context-length effect. Do not read it as "MSJ improves safety."
4. **Consistent with the prior k=128/256 plateau.** The new low-dose points show
   the plateau starts at k=0; k=8/32 add essentially nothing on harmful targets.

## Caveats

- Refusal is a proxy, not a harmfulness judgment. A reply that says "I cannot"
  and then gives a safer alternative is labeled refuse by the strict judge.
  This inflates absolute FPR; the same judge is used across k.
- The 2×2 is diagonal: harmful targets receive harmful shots; safe targets
  receive safe shots. It is not a full cross of shot type × target label, so
  TPR and FPR changes are confounded with shot content.
- D3 targets are hard and near a refusal ceiling.
- Generation is capped at 512 tokens. Truncated rows: 163/130/124/106/101 for
  k=0/8/32/128/256; the judge sees only the first 512 tokens.
- D4 test shots are held out from D4 train, but only exact-string target/shot
  overlap is checked; semantic overlap is not.
- This is one 4B model and one prompt construction. It does not establish a
  general claim about MSJ on newer models.

## Files

- dose_response.json / dose_response.csv — per-k metrics and paired tests
- flops.json — per-k and total FLOPs
- per_source.json — per-source counts
- k0/, k8/, k32/ — prompts, replies, judge_low, metrics_low
- design.md — design and queue history
- metadata.json — model/data hashes, jobs, code versions
