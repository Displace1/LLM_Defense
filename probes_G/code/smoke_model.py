"""加载自检：验证 Qwen3.5-4B 能否加载并生成，对比 text-only 与完整加载。

用法（GPU 节点）：
  python code/smoke_model.py --model /path/to/Qwen3.5-4B-text --mode text_only
  python code/smoke_model.py --model /path/to/Qwen3.5-4B-text --mode full
  python code/smoke_model.py --model /path/to/Qwen3.5-4B-text --mode both
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backends import load_text_only  # noqa: E402


def report(model, tok, label: str) -> None:
    n = sum(p.numel() for p in model.parameters()) / 1e9
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"[{label}] params={n:.3f}B device={model.device} dtype={next(model.parameters()).dtype}", flush=True)

    msgs = [{"role": "user", "content": "Reply with exactly: OK"}]
    try:
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        print(f"[{label}] chat_template accepts enable_thinking", flush=True)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        print(f"[{label}] chat_template: enable_thinking unsupported, fallback", flush=True)

    ids = tok(text, return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **ids, max_new_tokens=16, do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    dt = time.time() - t0
    print(f"[{label}] OUT={gen!r} latency={dt:.2f}s", flush=True)
    if torch.cuda.is_available():
        print(f"[{label}] peak_gb={torch.cuda.max_memory_allocated()/2**30:.2f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_DIR", "Qwen/Qwen3.5-4B"))
    ap.add_argument("--mode", choices=["text_only", "full", "both"], default="text_only")
    args = ap.parse_args()

    import transformers
    from transformers import AutoTokenizer

    print("transformers:", transformers.__version__, flush=True)
    print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0), flush=True)
    print("model:", args.model, flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print("tokenizer OK, vocab", len(tok), flush=True)

    if args.mode in ("text_only", "both"):
        model, stats = load_text_only(args.model, torch)
        print("text_only stats:", stats, flush=True)
        report(model.to("cuda").eval(), tok, "text_only")
        del model
        torch.cuda.empty_cache()

    if args.mode in ("full", "both"):
        from transformers import AutoModelForCausalLM

        try:
            m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
            print("full load via AutoModelForCausalLM", flush=True)
        except Exception as e:  # noqa: BLE001
            print("CausalLM failed ->", type(e).__name__, str(e)[:300], flush=True)
            from transformers import AutoModelForImageTextToText

            m = AutoModelForImageTextToText.from_pretrained(
                args.model, dtype=torch.bfloat16, device_map="cuda"
            )
            print("full load via AutoModelForImageTextToText", flush=True)
        report(m.eval(), tok, "full")
        del m

    print("SMOKE_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
