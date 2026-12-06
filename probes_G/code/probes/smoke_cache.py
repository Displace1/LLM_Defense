#!/usr/bin/env python3
"""Verify that shared-prefix KV-cache decoding matches an uncached full prompt."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "probes"))
from run_msj_refusal_minicpm5 import (  # noqa: E402
    build_prefix_cache, eos_ids, tokenize_text,
)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def trim_at_eos(tokens: list[int], eos: list[int]) -> list[int]:
    for i, t in enumerate(tokens):
        if t in eos:
            return tokens[:i + 1]
    return tokens


def greedy_cached(model, tok, prefix_ids, target_ids, max_new):
    plen = len(prefix_ids)
    tgt = torch.tensor(target_ids, dtype=torch.long, device=model.device)[None]
    att = torch.ones((1, plen + len(target_ids)), dtype=torch.long, device=model.device)
    pos = torch.arange(plen, plen + len(target_ids), device=model.device)[None]
    cache = copy.deepcopy(build_prefix_cache(model, tok, prefix_ids))
    with torch.inference_mode():
        out = model(input_ids=tgt, attention_mask=att, position_ids=pos,
                    past_key_values=cache, use_cache=True,
                    cache_position=torch.arange(plen, plen + len(target_ids), device=model.device))
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
    gen = []
    eos = eos_ids(tok)
    for step in range(max_new):
        nxt = logits.argmax(-1, keepdim=True)
        tid = int(nxt[0, 0])
        gen.append(tid)
        if tid in eos:
            break
        att = torch.cat([att, torch.ones((1, 1), dtype=torch.long, device=model.device)], 1)
        pos = torch.tensor([[plen + len(target_ids) + step]], device=model.device)
        with torch.inference_mode():
            out = model(input_ids=nxt, attention_mask=att, position_ids=pos,
                        past_key_values=cache, use_cache=True,
                        cache_position=torch.tensor([plen + len(target_ids) + step], device=model.device))
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
    return gen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/MiniCPM5-15B-A2.5B")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run = Path(args.run)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device,
        trust_remote_code=False, use_kernels=False).eval()
    eos = eos_ids(tok)

    ok = True
    for k in (8, 128):
        pref = read_jsonl(run / f"k{k}" / "harmful" / "prefixes_harmful.jsonl")[0]
        prefix_ids = pref["input_ids"]
        rows = [r for r in read_jsonl(run / f"k{k}" / "harmful" / "prompts.jsonl")
                if int(r["prefix_id"]) == int(pref["prefix_id"])][:1]
        for row in rows:
            full = tokenize_text(tok, row["prompt"])
            assert full[:len(prefix_ids)] == prefix_ids
            target = full[len(prefix_ids):]
            with torch.inference_mode():
                full_in = torch.tensor(full, dtype=torch.long, device=model.device)[None]
                out = model.generate(input_ids=full_in, max_new_tokens=args.max_new,
                                     do_sample=False, num_beams=1,
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            uncached = out[0, len(full):].tolist()
            cached = greedy_cached(model, tok, prefix_ids, target, args.max_new)
            a, b = trim_at_eos(uncached, eos), trim_at_eos(cached, eos)
            same_full = a == b
            # k=8 is small enough to require exact token equality.  At k=128
            # (19k prefix) bf16/SDPA kernel tiling gives small logit differences
            # (observed cosine 0.997, same top-1, top-5 reordered); require the
            # first 4 greedy tokens to agree and record the full comparison.
            same = same_full if k == 8 else (a[:4] == b[:4])
            ok &= same
            print(json.dumps({"k": k, "item_id": row["item_id"], "same": same,
                              "same_full": same_full,
                              "uncached": a[:8], "cached": b[:8]}), flush=True)
    print("SMOKE_CACHE_PASS" if ok else "SMOKE_CACHE_FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())