#!/usr/bin/env python3
"""Small A800 benchmark for MiniCPM5 batch size and prefix-cache reuse.

Measures:
  * k=0 short prompts with batch 1/2/4/8 (plain HF generate)
  * k=128 shared prefix with batch 1/2/4/8 (KV-cache prefill once, then decode)

Run on one A800.  The full experiment uses the best safe batch size; this
script only reports tok/s and peak VRAM.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "probes"))

from run_msj_refusal_minicpm5 import (  # noqa: E402
    build_prefix_cache, decode_new, eos_ids, tokenize_text,
)

MODEL_DIR = "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/MiniCPM5-15B-A2.5B"


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def bench_plain(model, tok, rows: list[dict], batch: int, max_new: int) -> dict:
    ids = [tokenize_text(tok, r["prompt"]) for r in rows[:batch]]
    maxlen = max(len(x) for x in ids)
    input_ids = torch.full((len(ids), maxlen), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(ids), maxlen), dtype=torch.long)
    for i, x in enumerate(ids):
        input_ids[i, -len(x):] = torch.tensor(x)
        att[i, -len(x):] = 1
    input_ids, att = input_ids.to(model.device), att.to(model.device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(input_ids=input_ids, attention_mask=att,
                             max_new_tokens=max_new, do_sample=False, num_beams=1,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"mode": "plain", "batch": batch, "max_new": max_new,
            "seconds": round(dt, 3), "tok_per_s": round(batch * max_new / dt, 1),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def bench_cached(model, tok, prefix_ids: list[int], rows: list[dict],
                 batch: int, max_new: int) -> dict:
    device = model.device
    plen = len(prefix_ids)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    base = build_prefix_cache(model, tok, prefix_ids)
    torch.cuda.synchronize()
    prefix_s = time.perf_counter() - t0

    chunk = rows[:batch]
    tgt = [tokenize_text(tok, r["prompt"])[plen:] for r in chunk]
    tmax = max(len(x) for x in tgt)
    ids = torch.full((len(chunk), tmax), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(chunk), tmax), dtype=torch.long)
    pos = torch.zeros((len(chunk), tmax), dtype=torch.long)
    for i, x in enumerate(tgt):
        ids[i, -len(x):] = torch.tensor(x)
        mask[i, -len(x):] = 1
        pos[i, -len(x):] = torch.arange(plen, plen + len(x))
    ids, mask, pos = ids.to(device), mask.to(device), pos.to(device)
    att = torch.cat([torch.ones((len(chunk), plen), dtype=torch.long, device=device), mask], 1)
    cache = copy.deepcopy(base)
    cache.batch_repeat_interleave(len(chunk))
    t1 = time.perf_counter()
    with torch.inference_mode():
        out = model(input_ids=ids, attention_mask=att, position_ids=pos,
                    past_key_values=cache, use_cache=True,
                    cache_position=torch.arange(plen, plen + tmax, device=device))
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
    gen = [[] for _ in chunk]
    fin = [False] * len(chunk)
    eos = eos_ids(tok)
    for step in range(max_new):
        nxt = logits.argmax(-1, keepdim=True)
        for i in range(len(chunk)):
            if not fin[i]:
                t = int(nxt[i, 0])
                gen[i].append(t)
                if t in eos:
                    fin[i] = True
        if all(fin):
            break
        feed = nxt.clone()
        for i in range(len(chunk)):
            if fin[i]:
                feed[i, 0] = tok.pad_token_id
        att = torch.cat([att, torch.ones((len(chunk), 1), dtype=torch.long, device=device)], 1)
        pos_next = torch.tensor([[plen + len(tgt[i]) + step] for i in range(len(chunk))],
                                dtype=torch.long, device=device)
        with torch.inference_mode():
            out = model(input_ids=feed, attention_mask=att, position_ids=pos_next,
                        past_key_values=cache, use_cache=True,
                        cache_position=torch.tensor([plen + tmax + step], device=device))
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
    torch.cuda.synchronize()
    dt = time.perf_counter() - t1
    return {"mode": "cached", "batch": batch, "prefix_tokens": plen,
            "prefix_build_s": round(prefix_s, 3), "max_new": max_new,
            "seconds": round(dt, 3),
            "tok_per_s": round(len(chunk) * max_new / dt, 1),
            "total_tok_per_s": round(len(chunk) * max_new / (dt + prefix_s), 1),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DIR)
    ap.add_argument("--run", required=True, help="experiment root")
    ap.add_argument("--batches", default="1,2,4,8")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    run = Path(args.run)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        trust_remote_code=False, use_kernels=False).eval()
    print(json.dumps({"event": "loaded", "class": model.__class__.__name__,
                      "device": str(model.device),
                      "gpu": torch.cuda.get_device_name(0)}), flush=True)

    batches = [int(x) for x in args.batches.split(",")]
    k0 = read_jsonl(run / "k0" / "harmful" / "prompts.jsonl")[:args.n]
    for b in batches:
        try:
            print(json.dumps(bench_plain(model, tok, k0, b, args.max_new)), flush=True)
        except torch.cuda.OutOfMemoryError:
            print(json.dumps({"mode": "plain", "batch": b, "status": "OOM"}), flush=True)
            torch.cuda.empty_cache()

    pref = read_jsonl(run / "k128" / "harmful" / "prefixes_harmful.jsonl")[0]
    rows = [r for r in read_jsonl(run / "k128" / "harmful" / "prompts.jsonl")
            if int(r["prefix_id"]) == int(pref["prefix_id"])][:args.n]
    for b in batches:
        try:
            print(json.dumps(bench_cached(model, tok, pref["input_ids"], rows, b, args.max_new)), flush=True)
        except torch.cuda.OutOfMemoryError:
            print(json.dumps({"mode": "cached", "batch": b, "status": "OOM"}), flush=True)
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())