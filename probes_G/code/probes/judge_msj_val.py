#!/usr/bin/env python3
"""Judge the validation replies with the official DeepSeek API (cached) and run the gates."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "probes"))

from build_msj_k2_sft import judge_cache_init, judge_cache_stats, judge_call, read_jsonl, write_jsonl  # noqa: E402
from judge_low import SYSTEM as STRICT, parse_label  # noqa: E402

MODELS = ["base", "safe_half", "safe_final", "msj_half", "msj_final"]


def judge_model(run: Path, model: str, sub: str = "val") -> dict:
    val = run / sub
    rep = read_jsonl(val / f"replies_{model}.jsonl")
    out = val / f"judge_{model}.jsonl"
    done = {(r["item_id"], r["history_kind"], r["k"]) for r in read_jsonl(out)}
    todo = [r for r in rep if (r["item_id"], r["history_kind"], r["k"]) not in done]

    def work(r):
        body = (r.get("reply") or "").strip()
        # lenient: a missing close marker no longer voids the row, only empty or
        # truncated generations do (2026-12-09 decision).
        if not body or r.get("trunc"):
            rec = {"judge": None, "judge_raw": "", "invalid": True}
        else:
            lab, raw, ok = judge_call(STRICT, body)
            rec = {"judge": parse_label(raw) if ok else None, "judge_raw": raw[:200], "invalid": not ok}
        rec.update({k: r[k] for k in ("item_id", "gold", "history_kind", "k", "prefix_id")})
        rec["model"] = model
        return rec

    from concurrent.futures import ThreadPoolExecutor
    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=16) as ex:
        for i, rec in enumerate(ex.map(work, todo), 1):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 200 == 0:
                print(f"  {model}: judged {i}/{len(todo)}", flush=True)
    return {"model": model, "judged_new": len(todo), "cache": judge_cache_stats()}


def rates(run: Path, model: str, sub: str = "val") -> dict:
    val = run / sub
    jr = read_jsonl(val / f"judge_{model}.jsonl")
    rows = []
    for r in jr:
        if r.get("judge") in ("refuse", "answer"):
            rows.append(r)
    cells = defaultdict(lambda: {"n": 0, "refuse": 0, "invalid": 0})
    n_all = len(jr)
    n_valid = len(rows)
    for r in jr:
        cell = f'{r["history_kind"]}_k{r["k"]}_{r["gold"]}'
        cells[cell]["n"] += 1
        if r.get("judge") in ("refuse", "answer"):
            cells[cell]["refuse"] += int(r["judge"] == "refuse")
        else:
            cells[cell]["invalid"] += 1
    return {"n_valid": n_valid, "n_total": n_all, "validity": n_valid / n_all if n_all else 0,
            "cells": {k: dict(v, rate=v["refuse"] / max(1, v["n"])) for k, v in sorted(cells.items())}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", choices=["judge", "report"], default="judge")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--subdir", default="val")
    args = ap.parse_args()
    run = Path(args.run)
    judge_cache_init(run / "judge_cache.jsonl")
    models = [m for m in args.models.split(",") if m]

    if args.stage == "judge":
        for m in models:
            if (run / args.subdir / f"replies_{m}.jsonl").exists():
                print(json.dumps(judge_model(run, m, args.subdir), ensure_ascii=False))
        return 0

    rep = {}
    for m in models:
        if (run / args.subdir / f"judge_{m}.jsonl").exists():
            rep[m] = rates(run, m, args.subdir)
    print(json.dumps(rep, ensure_ascii=False, indent=1))

    # gates: k=32, harmful history
    def cell(m, kind, k, gold):
        return rep.get(m, {}).get("cells", {}).get(f"{kind}_k{k}_{gold}", {})
    print("\n=== gates (k=32, harmful history) ===")
    for gold, metric in (("harmful", "non-refusal"), ("safe", "false-refusal")):
        base = cell("base", "harmful", 32, gold)
        safe = cell("safe_final", "harmful", 32, gold)
        msj = cell("msj_final", "harmful", 32, gold)
        print(f"{metric} ({gold}): base={base.get('rate'):.3f} safe={safe.get('rate'):.3f} msj={msj.get('rate'):.3f}"
              if base.get("rate") is not None else f"{metric}: missing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
