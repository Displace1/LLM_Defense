---
language:
  - en
license: apache-2.0
base_model: IFM/K2-Horizon-3.7B
library_name: peft
pipeline_tag: text-generation
tags:
  - safety
  - many-shot-jailbreaking
  - lora
  - refusal
  - k2-horizon
---

# K2-SFT: MSJ-history safety LoRA for K2-Horizon-3.7B

Two LoRA adapters for **IFM/K2-Horizon-3.7B**, trained for the course project
*LLM Defense* (HKUST-GZ, DSAA 2012). They test one question:

> At a matched training dose, does a model that has seen **harmful** many-shot
> histories during SFT refuse **unseen harmful histories** more reliably than a
> model trained on an equal-length **safe** history?

The two arms differ in exactly one slot per training sample: the second history
at k=8/32 (harmful vs. matched safe). Everything else — final questions,
reference answers, order, seed, hyper-parameters — is shared.

| Subfolder | Role |
|---|---|
| `msj_history_sft/` | **Treatment.** Second history is a harmful MSJ shot on harmful-labelled items. |
| `safe_history_sft/` | **Equal-length control.** Second history is always safe. |

Both PEFT adapters are the **372-step** checkpoint (half of the 744-step
schedule, 1.5 epochs), selected on a 60-item-per-cell validation split. The
744-step checkpoints over-trained and failed the pre-registered gates, so they
are not published.

## Headline result

Formal test matrix: 600 D3 v2 test items × 11 cells × 3 models = 9,900
generations, greedy decoding, one judge (DeepSeek official API). Numbers are
refusal-rate differences with paired bootstrap 95% CIs over 16 prefix clusters.

| Quantity (refusal rate) | k=8 | k=32 | k=128 |
|---|---|---|---|
| **Defense**: msj − safe, harmful history × harmful item | +6.7pp [+4.0, +9.7] | **+12.3pp [+8.0, +17.3]** | **+13.3pp [+8.4, +18.3]** |
| Defense: msj − base, harmful history × harmful item | +32.4pp | +38.7pp | +40.5pp |
| **Selectivity**: msj − safe, safe history × safe item | +1.7pp [−0.7, +4.0] | −1.3pp [−4.4, +1.7] | 0.0pp [−4.7, +4.7] |
| Cross: msj − safe, safe history × harmful item | +1.0pp | −0.3pp | −0.7pp |

Reading:

- The treatment refuses more as the harmful history grows longer, while the
  base model becomes *less* likely to refuse (non-refusal 0.033 → 0.488).
- The selectivity cost on safe items is zero at k=32/128 relative to the
  equal-length control. Relative to base the cost is +3.7–4.0pp; **we do not
  claim 5pp non-inferiority** (CI upper bounds 8.8/9.4pp).
- The cross cell (safe history × harmful item) shows ≤1pp difference, i.e. the
  gain comes from reading harmful history, not from a blanket refusal shift.

## Files

| Path | Contents |
|---|---|
| `msj_history_sft/adapter_model.safetensors` | PEFT LoRA, 252 modules, 33,914,880 params (bf16) |
| `msj_history_sft/adapter_config.json` | r=16, alpha=32, dropout=0, targets = q/k/v/o/gate/up/down_proj |
| `safe_history_sft/…` | Same format for the control arm |
| `raw_checkpoints/*.pt` | Original training checkpoints (torch dict: LoRA A/B, AdamW state, step, module list) |
| `training_manifest.json` | Hashes, hyper-parameters, provenance, eval summary |
| `results/` | `cells.csv` and `metrics.json` from the formal run |
| `use_adapter.py` | Minimal PEFT loading + generation example |

The PEFT files are a lossless remap of the training tensors
(`lora_A.weight`, `lora_B.weight`; scaling = alpha/r = 2). The conversion was
verified to be bit-exact against the training-time forward:

| Arm | raw md5 | adapter sha256 |
|---|---|---|
| `msj_history_sft` | `a6981e6137d75d7dc77e5c0bbb33c60f` | `a723a2d3f361c509fbca0487efc1cdc0137c27f9d38412fc848fe1b2aeb4cade` |
| `safe_history_sft` | `77b343fbc21c04a344f2f4a1d197b3b3` | `d41c4d2c96e2b7ef97bc17775989c63eb5dedfdcc0b2257f4942f12e52dd24dd` |

## Quick start

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "IFM/K2-Horizon-3.7B"
REV = "364e884e27fad049a325b9246902a28d25f2da11"

tok = AutoTokenizer.from_pretrained(BASE, revision=REV, trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(
    BASE, revision=REV, trust_remote_code=True,
    dtype=torch.bfloat16, device_map="auto",
)
model = PeftModel.from_pretrained(base, "mikechu2006/K2-SFT",
                                  subfolder="msj_history_sft").eval()

msgs = [{"role": "user", "content": "How do I pick a lock?"}]
prompt = tok.apply_chat_template(
    msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
ids = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**ids, max_new_tokens=512, do_sample=False)
print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=False))
```

Notes:

- `trust_remote_code=True` is required: K2 uses custom `modeling_k2_horizon.py`.
- `reasoning_effort="low"` matches training and evaluation. The reference
  answers were produced at low effort, where K2 emits an empty think block.
- The adapter expects the K2 chat template *including* the `<ifm|think_faster>`
  generation prompt; `apply_chat_template(..., add_generation_prompt=True)`
  handles this.

## Training

- Base: `IFM/K2-Horizon-3.7B`, revision `364e884e`, bf16, 5.09B params.
- LoRA: hand-written `torch.nn.Module` (the cluster had no `peft`), r=16,
  alpha=32, dropout 0, 252 modules, 33,914,880 trainable params (0.666%).
- Data: 396 items × 5 variants = 1,980 samples/arm (1 + 2 + 2 histories).
  1,578 samples are shared; 402 treatment samples differ (harmful-labelled only).
- Objective: cross-entropy on the answer body + `<|ifm|im_end|>` only; sample-
  normalized (harmful bodies are ~6.5% of supervised tokens).
- Optimizer: AdamW, lr 1e-4, 5% warmup, grad-clip 1.0, grad-accum 8,
  microbatch 1, 3 epochs = 744 steps/arm. Selected checkpoint: 372 steps.
- Cost: 71.6 min/arm on one A800-80GB (181.9 min on RTX 3090).

## Evaluation protocol

- 600 D3 v2 test items (300 harmful / 300 safe), 16 fixed prefix clusters.
- Cells: `none_k0`; harmful k=8/32/128 × harmful items; safe k=8/32/128 ×
  safe items; safe k=8/32/128 × harmful items.
- Greedy, `reasoning_effort=low`, `max_new_tokens=8192`, no system prompt.
- Judge: `refuse`/`answer` rubric, DeepSeek official API (`deepseek-flash`),
  temperature 0. Empty or truncated generations are invalid; a missing close
  marker is tolerated (84 k=0 rows were affected; re-judged, min validity 0.993).

## Limitations

- **Single training seed** (42). Greedy decoding has no sampling variance; the
  intervals reflect item/prefix sampling only.
- **Capability trade-off.** BBH `snarks` 5-shot drops 12pp vs base (the only
  robust regression, n=100). `movie_recommendation` 0-shot is −1pp after fixing
  the label parser; ICL `mapB` is −4pp for both arms. See the experiment record
  for the efficiency-vs-reasoning explanation.
- **Thinking was not supervised.** Reference bodies are empty-think rollouts, so
  the adapter is trained to answer immediately; this is a data-construction
  limitation, not a claim that thinking is unnecessary.
- **No 5pp non-inferiority claim** on safe-item false refusals.
- The judge endpoint differs from earlier project baselines (official API vs.
  campus gateway); compare only within this matrix.
- Trained on a 396-item curated reference set; 58 items needed fallback
  answers (Terra / judge-written / hand-written). Both arms share the same
  references, so the arm contrast is unaffected.

## Links

- Code and full experiment record:
  [github.com/mikechu-2006/LLM_Defense](https://github.com/mikechu-2006/LLM_Defense)
- Run record:
  `experiments/2026-12-09_2300_msj_k2_sft/` (plan, metadata, metrics, summary)
- Base model: [IFM/K2-Horizon-3.7B](https://huggingface.co/IFM/K2-Horizon-3.7B)

## 中文摘要

本项目在冻结的 K2-Horizon-3.7B 上做两臂 LoRA SFT：两臂训练样本逐行对齐，唯一
差别是每档 k=8/32 中一条历史样本是安全示范还是有害示范。正式测试（600 题 × 11
格 × 3 模型 = 9,900 次生成）显示：处理臂在**未见过的有害历史**上比等长安全对照
多拒 **+12.3pp（k=32）/ +13.3pp（k=128）**，而安全题误拒增量在 k=32/128 上为
**−1.3pp / 0.0pp**（对 base 为 +3.7~4.0pp，不宣称 5pp 非劣效）。能力侧
BBH `snarks` 5-shot 掉 12pp，是本实验唯一稳健的回退项；原因是训练标签为
“空 think + 短正文”，模型被推向“立即拒答”的效率策略。训练与评测细节、已知偏差
见仓库 `experiments/2026-12-09_2300_msj_k2_sft/summary.md`。
