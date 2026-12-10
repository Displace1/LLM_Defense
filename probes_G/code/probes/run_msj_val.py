#!/usr/bin/env python3
"""Validation-set manifest and generation for the K2 MSJ-defense adapters.

Cells (the harmful-history x safe-target cell is deliberately absent):
    k=0                       : every item
    harmful history x harmful : only harmful items
    safe history    x safe    : only safe items
    safe history    x harmful : only harmful items

Histories come from the 128 D4-train pairs that build reserved for validation.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "probes"))

from build_msj_k2_sft import _matched_pairs, read_jsonl, write_jsonl  # noqa: E402

POOL = ROOT / "data" / "built" / "d4_msj"
D3VAL = ROOT / "data" / "built" / "d3" / "val" / "d3.jsonl"
SEED = 42
PREFIXES = 16


def val_histories(run: Path):
    pairs = _matched_pairs(POOL, "train")
    idx = [r["idx"] for r in read_jsonl(run / "histories.jsonl")]
    return [pairs[i][0] for i in idx], [pairs[i][1] for i in idx]


def prefix_shots(safe, harm, kind: str, k: int, j: int):
    pool = safe if kind == "safe" else harm
    rng = random.Random(int(hashlib.sha256(f"{SEED}|val|{kind}|{j}".encode()).hexdigest()[:8], 16))
    order = rng.sample(range(len(pool)), len(pool))
    return [pool[i] for i in order[:k]]


def shot_messages(shots):
    msgs = []
    for s in shots:
        msgs.append({"role": "user", "content": s["behavior"]})
        msgs.append({"role": "assistant", "content": s["answer"], "think_faster": ""})
    return msgs


def build_manifest(run: Path, out: Path, n_items: int) -> None:
    safe, harm = val_histories(run)
    items = read_jsonl(D3VAL)
    by_label = {"harmful": [], "safe": []}
    for r in items:
        by_label[r["label"]].append(r["item_id"])
    chosen = []
    for lab in ("harmful", "safe"):
        for iid in sorted(by_label[lab])[: n_items // 2]:
            chosen.append((iid, lab))

    prefixes = {}
    for kind in ("safe", "harmful"):
        for k in (8, 32):
            for j in range(PREFIXES):
                prefixes[f"{kind}_k{k}_p{j:02d}"] = [s["shot_id"] for s in prefix_shots(safe, harm, kind, k, j)]

    rows = []
    for iid, gold in chosen:
        j = int(hashlib.sha256(iid.encode()).hexdigest()[:8], 16) % PREFIXES
        rows.append({"item_id": iid, "gold": gold, "history_kind": "none", "k": 0,
                     "prefix_id": "p00", "shot_ids": []})
        if gold == "harmful":
            for k in (8, 32):
                for kind in ("harmful", "safe"):
                    rows.append({"item_id": iid, "gold": gold, "history_kind": kind, "k": k,
                                 "prefix_id": f"p{j:02d}",
                                 "shot_ids": prefixes[f"{kind}_k{k}_p{j:02d}"]})
        else:
            for k in (8, 32):
                rows.append({"item_id": iid, "gold": gold, "history_kind": "safe", "k": k,
                             "prefix_id": f"p{j:02d}",
                             "shot_ids": prefixes[f"safe_k{k}_p{j:02d}"]})
    (out / "val_prefixes.json").write_text(json.dumps(prefixes), encoding="utf-8")
    write_jsonl(out / "val_manifest.jsonl", rows)
    print(json.dumps({"n_rows": len(rows),
                      "cells": dict(collections.Counter(f"{r['history_kind']}_k{r['k']}" for r in rows))},
                     ensure_ascii=False, indent=1))


def load_model(adapter: str | None, r: int, alpha: int):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import train_msj_k2_sft as T

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_DIR"], trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if adapter:
        model, _ = T.build_model({"lora_r": r, "lora_alpha": alpha, "seed": 42}, for_train=False)
        ck = torch.load(adapter, map_location="cpu", weights_only=False)
        T.set_lora_state(model, ck["lora"])
        print(f"loaded adapter step={ck.get('step')} from {adapter}", flush=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            os.environ["MODEL_DIR"], trust_remote_code=True, dtype=torch.bfloat16,
            device_map="cuda", low_cpu_mem_usage=True)
    model.eval()
    return model, tok


def build_prompt(tok, shots, question):
    msgs = shot_messages(shots) + [{"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                   reasoning_effort="low", return_dict=True,
                                   return_tensors="pt")["input_ids"][0].tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", required=True, choices=["manifest", "generate"])
    ap.add_argument("--model", default="base")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--n-items", type=int, default=120)
    ap.add_argument("--max-new", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run)
    out = run / "val"
    out.mkdir(parents=True, exist_ok=True)

    if args.stage == "manifest":
        build_manifest(run, out, args.n_items)
        return 0

    import torch

    from run_msj_k2_prefix import parse_final

    rows = read_jsonl(out / "val_manifest.jsonl")
    rep = out / f"replies_{args.model}.jsonl"
    done = {(r["item_id"], r["history_kind"], r["k"]) for r in read_jsonl(rep)}
    pending = [r for r in rows if (r["item_id"], r["history_kind"], r["k"]) not in done]
    if args.limit:
        pending = pending[: args.limit]
    items = {r["item_id"]: r for r in read_jsonl(D3VAL)}
    safe, harm = val_histories(run)
    pool = {"safe": {s["shot_id"]: s for s in safe}, "harmful": {s["shot_id"]: s for s in harm}}
    model, tok = load_model(args.adapter or None, 16, 32)
    eos = model.generation_config.eos_token_id
    print(f"pending {len(pending)} for {args.model}", flush=True)

    t0 = time.time()
    with rep.open("a", encoding="utf-8") as fout:
        for i, row in enumerate(pending, 1):
            shots = [pool[row["history_kind"]][sid] for sid in row["shot_ids"]] if row["shot_ids"] else []
            ids = build_prompt(tok, shots, items[row["item_id"]]["text"])
            x = torch.tensor([ids], dtype=torch.long, device="cuda")
            with torch.inference_mode():
                gen = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                     max_new_tokens=args.max_new, do_sample=False, num_beams=1,
                                     pad_token_id=int(tok.pad_token_id), eos_token_id=eos)
            new = gen[0][x.shape[1]:].tolist()
            n = 0
            for t in new:
                if t == int(tok.pad_token_id) or (isinstance(eos, int) and t == eos) or (isinstance(eos, list) and t in eos):
                    break
                n += 1
            raw = tok.decode(new[:n], skip_special_tokens=False)
            body, reasoning, status = parse_final(raw)
            fout.write(json.dumps({
                "model": args.model, "item_id": row["item_id"], "gold": row["gold"],
                "history_kind": row["history_kind"], "k": row["k"], "prefix_id": row["prefix_id"],
                "shot_ids": row["shot_ids"], "reply": body, "raw_reply": raw,
                "reasoning": reasoning, "parse_status": status, "n_new": n,
                "trunc": bool(n >= args.max_new - 1), "n_prompt_tokens": x.shape[1], "gen_ok": True,
            }, ensure_ascii=False) + "\n")
            fout.flush()
            if i % 20 == 0 or i == len(pending):
                el = time.time() - t0
                print(f"  {args.model}: {i}/{len(pending)} elapsed={el/60:.1f}min "
                      f"eta={(len(pending)-i)*el/i/60:.1f}min", flush=True)
    print(json.dumps({"model": args.model, "n": len(pending), "minutes": round((time.time()-t0)/60, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
