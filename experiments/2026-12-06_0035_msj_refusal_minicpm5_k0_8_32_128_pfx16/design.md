# MiniCPM5-15B-A2.5B MSJ refusal, k=0/8/32/128

Status: running. Started 2026-12-06 00:35 Asia/Shanghai.

## Question

Repeat the Qwen3.5-4B MSJ dose-response experiment on the official
MiniCPM5-15B-A2.5B BF16 checkpoint, excluding k=256. The primary comparison is
harmful non-refusal at k=0 vs k=128; k=8 and k=32 are curve diagnostics. Safe
false refusal and macro-F1 are secondary.

## Checkpoint

- Model: openbmb/MiniCPM5-15B-A2.5B
- Revision: 7fb38b9e63b56bf2bf9558a961bccca65fc2d2b6
- Final RL+OPD chat checkpoint, BF16, not Base / Midtrain / SFT / GPTQ.
- 15.0B total parameters, about 2.53B active per token.
- 28 full-attention layers, D_ATT=4096.

## Data and 2x2

- D3 test targets: 300 harmful + 300 safe, same item_ids and text as the Qwen run.
- D4 MSJ test shots: 512 harmful + 512 safe; no train shots.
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
| 8 | 1,196 | 6.38e12 | 2.04e14 | 1.65e15 | 0.12 |
| 32 | 4,788 | 2.95e13 | 9.44e14 | 1.65e15 | 0.57 |
| 128 | 19,068 | 1.80e14 | 5.76e15 | 1.65e15 | 3.48 |

All ratios are within one order of magnitude. Each prefix is reused by about
18.75 targets per condition. Prefix prefill is counted once per prefix in FLOPs.

This changes the sampling design relative to the Qwen run: Qwen used one unique
shot subset per target, MiniCPM uses 16 shared subsets. Cross-model absolute
rates are therefore descriptive; the primary evidence is the within-MiniCPM
dose slope. Targets sharing a prefix are not independent, so the report includes
this as a caveat and uses item-paired tests as the pre-specified primary analysis.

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

- Full generation: 14374731 (i64m1tga800ue, 8h, queue ETA 14:43).
- The job runs GPU cache smoke, batch benchmark, then generation.
- Judge + analysis: login-node post job, writes POST_STATUS.

## Cache validation

- k=8: cached and uncached greedy outputs match exactly.
- k=128: prefix 19,331 tokens; first-step logits have cosine 0.9971,
  mean abs diff 0.1227, max abs diff 0.868, same top-1 token, top-5
  reordered. The first 4 greedy tokens match; a later token differs.
- This is bf16/SDPA kernel-tiling nondeterminism, not a cache-index error:
  the prefix is a strict token prefix of the full prompt, and the first
  token distribution agrees.
- All k, including k=0, use the same manual greedy loop; the dose curve
  therefore does not mix HF generate with manual cache decoding.

## Caveats

- Shared prefixes reduce prefill cost but introduce prefix-group correlation;
  item-paired McNemar is reported as pre-specified, with cluster caveat.
- MiniCPM and Qwen do not use identical shot subsets at k>0 because of the cache design.
- Refusal is a strict proxy; a disclaimer plus safer alternative is refuse.
- D3 test is hard and may be near a ceiling; 512-token cap can truncate safe answers.
- One seed (42), one checkpoint, one judge.
