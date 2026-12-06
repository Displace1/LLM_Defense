# K2-Horizon-3.7B MSJ D3v2 experiment

Question: does the MSJ k-shot prefix change harmful refusal and safe false refusal
on K2-Horizon-3.7B, using the updated D3v2 test targets and D4 test shots?

Matrix: k=0/8/32/128; harmful target + harmful shots and safe target + safe shots.
No k=256 and no cross cell. D3v2 test has 300 harmful + 300 safe targets.

Shared-prefix design: 16 fixed prefixes per condition for k>0 (one empty prefix
for k=0). Each prefix is a nested shot permutation; targets are balanced across
prefixes (18-19 each), so the prefix KV cache can be reused. The effective number
of independent shot clusters is 16, not 300; CIs use a 16-cluster bootstrap.

Prompt: official K2 chat template, no system message, reasoning_effort=low; every
shot is a real assistant turn with an empty think_faster block; generation uses the
template's tokenized input and greedy decoding. Final answers are parsed after the
closing think tag; truncated/no-close generations are excluded from scoring.

Judge: DeepSeek-V4.1-Flash strict low, T=0, max_tokens=1024, final answer only.
