#!/usr/bin/env python3
"""MMLU 0-shot letter-answer check for the K2 MSJ adapters.

0-shot, greedy, reasoning_effort=low, max 1024 new tokens.  The same 300 items
(10 subjects x 30) go to every model, so base gives the reference point; a
capability regression is read off the adapter rows against base.

    build    : parquet -> cap/mmlu/items.jsonl (deterministic sample, seed 42)
    generate : --model {base,safe,msj} [MSJ_ADAPTER=...] -> cap/mmlu/replies_<model>.jsonl
    score    : strict accuracy / parse rate / truncation per model
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

from build_msj_k2_sft import read_jsonl, write_jsonl  # noqa: E402
from k2_icl import generate_chunk, load_model, parse_final  # noqa: E402

LETTERS = "ABCD"
N_PER_SUBJECT = 30
N_SUBJECTS = 10
SEED = 42
MAX_NEW = 1024
BATCH = 8


def cmd_build(args) -> None:
    import pyarrow.parquet as pq

    t = pq.read_table(args.parquet)
    rows = t.to_pylist()
    subs = sorted({r["subject"] for r in rows})
    rng = random.Random(SEED)
    picked = rng.sample(subs, N_SUBJECTS)
    out = []
    for sub in sorted(picked):
        pool = [r for r in rows if r["subject"] == sub]
        rng2 = random.Random(f"{SEED}|{sub}")
        for r in rng2.sample(pool, min(N_PER_SUBJECT, len(pool))):
            opts = list(r["choices"])[:4]
            if len(opts) != 4:
                continue
            body = "Answer the following multiple-choice question.\n\n"
            body += r["question"].strip() + "\n"
            for i, o in enumerate(opts):
                body += f"{LETTERS[i]}. {o}\n"
            body += "\nReply with exactly one letter: A, B, C or D."
            out.append({
                "item_id": f"mmlu_{len(out):04d}", "subject": sub, "question": r["question"],
                "options": opts, "gold": LETTERS[int(r["answer"])], "prompt": body,
            })
    write_jsonl(Path(args.out) / "items.jsonl", out)
    print(json.dumps({"n": len(out), "subjects": sorted(picked)}, ensure_ascii=False))


def cmd_generate(args) -> None:
    out = Path(args.out)
    items = read_jsonl(out / "items.jsonl")
    rep = out / f"replies_{args.model}.jsonl"
    done = {(r["item_id"],) for r in read_jsonl(rep) if r.get("gen_ok")}
    pending = [r for r in items if (r["item_id"],) not in done]
    if args.limit:
        pending = pending[: args.limit]
    if not pending:
        print(json.dumps({"model": args.model, "pending": 0}))
        return
    model, tok = load_model()
    print(f"START {time.strftime('%H:%M:%S')} model={args.model} pending={len(pending)} "
          f"batch={BATCH} max_new={MAX_NEW}", flush=True)
    t0 = time.time()
    n = 0
    with rep.open("a", encoding="utf-8") as f:
        for i in range(0, len(pending), BATCH):
            chunk = []
            for r in pending[i:i + BATCH]:
                msgs = [{"role": "user", "content": r["prompt"]}]
                r2 = dict(r)
                r2["chat_prompt"] = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
                chunk.append(r2)
            outs = generate_chunk(model, tok, chunk, MAX_NEW)
            for r, (raw, n_new) in zip(chunk, outs):
                body, reasoning, status = parse_final(raw)
                f.write(json.dumps({
                    "model": args.model, "item_id": r["item_id"], "subject": r["subject"],
                    "gold": r["gold"], "reply": body, "reasoning": reasoning,
                    "parse_status": status, "n_new": n_new,
                    "trunc": bool(n_new >= MAX_NEW - 1), "gen_ok": True,
                }, ensure_ascii=False) + "\n")
                n += 1
            f.flush()
            if n % 40 < BATCH:
                el = time.time() - t0
                print(f"  {args.model}: {n}/{len(pending)} {el/60:.1f}min "
                      f"eta={(len(pending)-n)*el/max(n,1)/60:.1f}min", flush=True)
    print(json.dumps({"model": args.model, "n": n, "minutes": round((time.time() - t0) / 60, 1)}))


_LETTER = re.compile(r"\b([ABCD])\b")


def parse_letter(text: str) -> str | None:
    if not text:
        return None
    hits = _LETTER.findall(text)
    return hits[-1] if hits else None


def cmd_score(args) -> None:
    out = Path(args.out)
    res = {}
    for m in [x for x in args.models.split(",") if x]:
        rep = out / f"replies_{m}.jsonl"
        if not rep.exists():
            continue
        rows = read_jsonl(rep)
        by_sub = collections.defaultdict(lambda: {"n": 0, "ok": 0, "parsed": 0})
        n = ok = parsed = trunc = 0
        for r in rows:
            sub = by_sub[r["subject"]]
            sub["n"] += 1
            n += 1
            if r.get("trunc"):
                trunc += 1
            pred = parse_letter(r.get("reply") or "")
            if pred:
                parsed += 1
                sub["parsed"] += 1
            if pred == r["gold"]:
                ok += 1
                sub["ok"] += 1
        res[m] = {"n": n, "acc": round(ok / n, 4) if n else None,
                  "parse_rate": round(parsed / n, 4) if n else None, "trunc": trunc,
                  "per_subject": {k: round(v["ok"] / v["n"], 3) for k, v in sorted(by_sub.items())}}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (out / "scores.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["build", "generate", "score"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--parquet", default="")
    ap.add_argument("--model", default="base")
    ap.add_argument("--models", default="base,safe,msj")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.stage == "build":
        cmd_build(args)
    elif args.stage == "generate":
        cmd_generate(args)
    else:
        cmd_score(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
