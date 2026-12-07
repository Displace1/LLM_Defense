#!/usr/bin/env python3
"""GPU smoke: one k=0 and one k=128 cached generation, verify reply text."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "probes"))
from run_msj_refusal_minicpm5 import generate_cached  # noqa: E402


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    run = Path(sys.argv[1])
    model_dir = "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/MiniCPM5-15B-A2.5B"
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda",
        trust_remote_code=False, use_kernels=False).eval()
    ok = True

    for k in (0, 128):
        if k == 0:
            rows = read_jsonl(run / "k0" / "harmful" / "prompts.jsonl")[:3]
            prefix_ids = []
        else:
            pref = read_jsonl(run / "k128" / "harmful" / "prefixes_harmful.jsonl")[0]
            prefix_ids = pref["input_ids"]
            rows = [r for r in read_jsonl(run / "k128" / "harmful" / "prompts.jsonl")
                    if int(r["prefix_id"]) == int(pref["prefix_id"])][:3]
        passed = False
        for row in rows:
            d = Path(f"/tmp/mc5_record_smoke/k{k}")
            d.mkdir(parents=True, exist_ok=True)
            out = d / "replies.jsonl"
            if out.exists():
                out.unlink()
            with out.open("a", encoding="utf-8") as f:
                generate_cached(model, tok, [row], prefix_ids, f, 1)
            rec = read_jsonl(out)[-1]
            reply = rec.get("reply")
            good = isinstance(reply, str) and bool(reply.strip())
            print(json.dumps({"k": k, "item_id": row["item_id"],
                              "has_reply": isinstance(reply, str),
                              "reply_chars": len(reply or ""),
                              "n_new": rec.get("n_new"),
                              "trunc": rec.get("trunc"),
                              "head": (reply or "")[:80]}), flush=True)
            if good:
                passed = True
                break
        ok &= passed
    print("SMOKE_RECORD_PASS" if ok else "SMOKE_RECORD_FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
