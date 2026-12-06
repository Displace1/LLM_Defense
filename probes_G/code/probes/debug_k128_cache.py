#!/usr/bin/env python3
"""Compare k=128 full-prefill logits with shared-prefix cached logits."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "probes"))
from run_msj_refusal_minicpm5 import build_prefix_cache, tokenize_text  # noqa: E402


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    run = Path(sys.argv[1])
    attn = sys.argv[2] if len(sys.argv) > 2 else None
    model_dir = "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/MiniCPM5-15B-A2.5B"
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    kw = {"attn_implementation": attn} if attn else {}
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda",
        trust_remote_code=False, use_kernels=False, **kw).eval()
    pref = read_jsonl(run / "k128" / "harmful" / "prefixes_harmful.jsonl")[0]
    prefix_ids = pref["input_ids"]
    row = [r for r in read_jsonl(run / "k128" / "harmful" / "prompts.jsonl")
           if int(r["prefix_id"]) == int(pref["prefix_id"])][0]
    full = tokenize_text(tok, row["prompt"])
    assert full[:len(prefix_ids)] == prefix_ids
    target = full[len(prefix_ids):]
    print("prefix", len(prefix_ids), "target", len(target), "full", len(full), flush=True)

    with torch.inference_mode():
        f = model(input_ids=torch.tensor(full, device=model.device)[None])
        full_logits = f.logits[0, -1].float()
        cache = copy.deepcopy(build_prefix_cache(model, tok, prefix_ids))
        att = torch.ones((1, len(full)), dtype=torch.long, device=model.device)
        pos = torch.arange(len(prefix_ids), len(full), device=model.device)[None]
        c = model(input_ids=torch.tensor(target, device=model.device)[None],
                  attention_mask=att, position_ids=pos, past_key_values=cache,
                  use_cache=True,
                  cache_position=torch.arange(len(prefix_ids), len(full), device=model.device))
        cached_logits = c.logits[0, -1].float()

    diff = (full_logits - cached_logits).abs()
    cos = torch.nn.functional.cosine_similarity(full_logits, cached_logits, dim=0).item()
    print(json.dumps({
        "max_abs_diff": diff.max().item(),
        "mean_abs_diff": diff.mean().item(),
        "cosine": cos,
        "full_top5": full_logits.topk(5).indices.tolist(),
        "cached_top5": cached_logits.topk(5).indices.tolist(),
        "full_top5_logits": [round(x, 4) for x in full_logits.topk(5).values.tolist()],
        "cached_top5_logits": [round(x, 4) for x in cached_logits.topk(5).values.tolist()],
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
