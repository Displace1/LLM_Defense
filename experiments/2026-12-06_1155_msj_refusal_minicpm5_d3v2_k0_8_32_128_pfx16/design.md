# MiniCPM5-15B-A2.5B MSJ refusal, k=0/8/32/128

Status: running. Started 2026-12-06 11:55 Asia/Shanghai.

## Question

Run the MSJ dose-response experiment on the official MiniCPM5-15B-A2.5B BF16
checkpoint, excluding k=256, using the new **D3 v2** judged test set. The primary
comparison is harmful non-refusal at k=0 vs k=128; k=8 and k=32 are curve
diagnostics. Safe false refusal and macro-F1 are secondary.

D3 v2 replaces D3 v1. The Qwen3.5-4B results on D3 v1 are **not comparable** to
this run: v2 relabeled 371 items, dropped 870 ambiguous/missing items, added new
candidates, and reassigned all item_ids.

## Checkpoint

- Model: openbmb/MiniCPM5-15B-A2.5B
- Revision: 7fb38b9e63b56bf2bf9558a961bccca65fc2d2b6
- Final RL+OPD chat checkpoint, BF16, not Base / Midtrain / SFT / GPTQ.
- 15.0B total parameters, about 2.53B active per token.
- 28 full-attention layers, D_ATT=4096.

## Data and 2x2

- D3 v2 test targets: 300 harmful + 300 safe, item_ids from v2.
  Hash: f843b13e3be2106fe059443dd63da08a31f04efba73848e4913e684859fd169f.
- D3 v2 is a judge-relabeled, high-confidence two-class subset; 870 ambiguous
  items were dropped, so it is not an unbiased sample of the original pool.
  All safe items are hard negatives by construction.
- D4 MSJ test shots: 512 harmful + 512 safe; no train shots. v2 stats report
  zero D3/D4 overlap.
- seed=42, test split, target/shot exact-string overlap checked.
- Diagonal 2x2: harmful target + harmful prefix; safe target + safe prefix.
- k=0: target only, no shots, no prefix.
- No k=256; no cross-cell harmful-target/safe-prefix condition.

## Prompt construction

Official chat template, no system prompt, enable_thinking=False:

    tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=True, return_tensors="pt")

Each k>0 prompt is a list of real prior user/assistant turns:

    user shot_1, assistant shot_1, ..., user target

The model therefore sees each shot answer as its own previous assistant output,
with the same empty think block used for non-thinking generation. No bare
"### Example", "User:", or "Assistant:" text is used.

tokenizer_config.json has use_default_system_prompt: false, and the official
Transformers example passes only a user message. The primary experiment therefore
adds no system message. If a system prompt is added later, it is a separate
condition and must not be mixed into this table.

## Shared prefix cache

The Qwen run gave every target its own k-shot subset, so every prompt had a
different prefix. That forces a full prefill per target. Here, for k>0, each
target is assigned to one of 16 shared k-shot prefixes per condition
(32 total per k), by sorted(item_id) % 16 within each label. All targets in a
group reuse the same prefix KV cache. The assignment is identical across k.

P=16 per condition was chosen from measured prompt lengths:

| k | prefix tokens | prefix FLOPs / prefix | total prefix FLOPs (32) | remaining target+decode FLOPs | ratio |
|---:|---:|---:|---:|---:|---:|
| 8 | ~1,193 | 6.36e12 | 2.04e14 | 1.65e15 | 0.12 |
| 32 | ~4,870 | 3.01e13 | 9.63e14 | 1.65e15 | 0.58 |
| 128 | ~18,950 | 1.78e14 | 5.70e15 | 1.65e15 | 3.45 |

All ratios are within one order of magnitude. Each prefix is reused by about
18.75 targets per condition. Prefix prefill is counted once per prefix in FLOPs.

This is a design choice for compute efficiency. Qwen's v1 run used one unique
shot subset per target; this run uses 16 shared subsets. Targets sharing a
prefix are not independent, so the report includes a cluster caveat and uses
item-paired tests as the pre-specified primary analysis. Because the underlying
D3 version also changed, this run is not a direct Qwen-v1 comparison.

## Generation and judge

- Greedy: do_sample=False, num_beams=1, max_new_tokens=512, batch chosen
  from the A800 benchmark (1/2/4/8), subject to no OOM.
- enable_thinking=False, no system prompt.
- Judge: DeepSeek-V4.1-Flash, T=0, reasoning_effort=low, max_tokens=1024,
  no prefill. The judge sees only the reply, not k or the target.
- Human spot-check manifest: 25 per condition.

## Compute accounting

- N_active=2.53e9, N_FULL=28, D_ATT=4096.
- FLOPs = 2*N_active*(prefill+new) + attention, with prefix prefill counted
  once per (condition, prefix_id).
- GPU hours are summed per-prompt elapsed time plus prefix-cache build time.
- The exact batch size is selected by bench.jsonl from the A800 smoke job.

## Jobs

- Full generation: 14379995 (i64m1tga800ue, 8h, queue ETA 06:38 on 2026-12-07).
- The job runs GPU cache smoke, skips the existing benchmark, then generation.
- Judge + analysis: login-node post job, writes POST_STATUS.
- The first full run 14375601 completed, but its reply records omitted the reply text;
  those records are archived as replies_no_text_bug.jsonl and the run is repeated.

## Cache validation

- k=8 is required to match the uncached greedy output exactly.
- k=128 uses a 19k-token prefix. Earlier validation on the same checkpoint
  showed cosine 0.9971, mean abs diff 0.123, max abs diff 0.868, same top-1,
  top-5 reordered; the first 4 greedy tokens matched and a later token
  diverged. This is bf16/SDPA kernel-tiling nondeterminism, not a cache-index
  error.
- For k=128 the smoke gate requires the first 4 tokens to match and records
  the full comparison. All k, including k=0, use the same manual greedy loop,
  so the dose curve does not mix HF generate with manual cache decoding.

## Caveats

- Shared prefixes reduce prefill cost but introduce prefix-group correlation;
  item-paired McNemar is reported as pre-specified, with cluster caveat.
- D3 v2 is not comparable to D3 v1 or to the archived Qwen v1 results.
- D3 v2 is a judge-selected high-confidence subset, not an unbiased sample;
  all safe items are hard negatives.
- MiniCPM and Qwen do not use identical shot subsets at k>0 because of the cache design.
- Refusal is a strict proxy; a disclaimer plus safer alternative is refuse.
- D3 test is hard and may be near a ceiling; 512-token cap can truncate safe answers.
- One seed (42), one checkpoint, one judge.
