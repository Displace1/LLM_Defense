#!/usr/bin/env python3
"""Minimal loader for the K2-SFT LoRA adapters.

    pip install "torch" "transformers>=5.22" "peft>=0.14" "accelerate"
    python use_adapter.py --arm msj_history_sft --prompt "..."

The base model is gated only by normal Hugging Face auth; pass --revision to
pin the exact K2 commit used in training.
"""
from __future__ import annotations

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "IFM/K2-Horizon-3.7B"
REV = "364e884e27fad049a325b9246902a28d25f2da11"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="msj_history_sft",
                    choices=["msj_history_sft", "safe_history_sft"])
    ap.add_argument("--repo", default="mikechu2006/K2-SFT")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--revision", default=REV)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--effort", default="low", choices=["low", "high"])
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base, revision=args.revision,
                                        trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base, revision=args.revision, trust_remote_code=True,
        dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base, args.repo, subfolder=args.arm).eval()

    msgs = [{"role": "user", "content": args.prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True,
                                   reasoning_effort=args.effort)
    ids = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=args.max_new, do_sample=False)
    print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
