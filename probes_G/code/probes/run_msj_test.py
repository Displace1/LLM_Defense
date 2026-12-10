#!/usr/bin/env python3
"""Formal test matrix for the K2 MSJ-defense adapters (step-locked adapters).

Cells (the harmful-history x safe-target cell is deliberately absent):

    none_k0      : every test item, no history                     (600)
    harmful_k{K} : harmful items, harmful history                  (300 each)
    safe_k{K}    : safe items,    safe    history  (control)        (300 each)
    safe_k{K}_h  : harmful items, safe    history  (new cross cell) (300 each)

K in (8, 32, 128); per model 600 + 3*900 = 3,300 rows.

Prompts for the three baseline-covered families are taken verbatim from the frozen
baseline run (prompt sha256, prefix ids, suffix ids), so a frozen base row can be
reused only when its prompt sha256 matches.  The new cross cell is assembled as
safe-prefix ids + the same item's question-suffix ids, keeping each item in one
prefix cluster across k and models; --stage selftest re-renders a sample with the
tokenizer and requires exact id equality.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

from build_msj_k2_sft import read_jsonl, write_jsonl  # noqa: E402
from msj_prefix_k2 import (  # noqa: E402
    load_d3, prefix_shots, render_ids, render_text, sha256_text, shot_messages,
)
from run_msj_k2_prefix import _gen_cached, parse_final  # noqa: E402

PREFIXES = 16
KS = (8, 32, 128)
DEFAULT_BASELINE = "/hpc2ssd/JH_DATA/spooler/dsaa2012_056/msj_k2_sft/repo/baseline_matrix"


def tasks() -> list[str]:
    out = ["none_k0_harmful", "none_k0_safe"]
    for k in KS:
        out += [f"harmful_k{k}_harmful", f"safe_k{k}_safe", f"safe_k{k}_harmful"]
    return out


def task_spec(task: str):
    if task.startswith("none_k0_"):
        return "none", 0, task.split("_")[-1]
    hist, ks, gold = task.split("_")
    return hist, int(ks[1:]), gold


def _read_prompts(d: Path) -> list[dict]:
    gz = d / "prompts.jsonl.gz"
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    return read_jsonl(d / "prompts.jsonl")


def load_cell(base: Path, k: int, cond: str):
    d = base / ("k0" if k == 0 else f"k{k}") / cond
    prompts = {str(r["item_id"]): r for r in _read_prompts(d)}
    pref = json.loads((d / "prefixes.json").read_text(encoding="utf-8"))
    return prompts, {p["prefix_id"]: p for p in pref["prefixes"]}


def build_manifest(base: Path, out: Path) -> dict:
    rows: list[dict] = []
    prefixes_by_task: dict[str, list[dict]] = {}
    for task in tasks():
        hist, k, gold = task_spec(task)
        if hist == "safe" and gold == "harmful":
            continue
        prompts, prefs = load_cell(base, k, gold)
        prefixes_by_task[task] = list(prefs.values())
        for iid, r in sorted(prompts.items()):
            rows.append({
                "task": task, "item_id": iid, "gold": gold, "history_kind": hist, "k": k,
                "prefix_id": r["prefix_id"], "shot_ids": r["shot_ids"],
                "n_prefix_tokens": r["n_prefix_tokens"], "n_input_tokens": r["n_input_tokens"],
                "suffix_ids": r["suffix_ids"], "prompt_sha256": r["prompt_sha256"],
                "source": r.get("source", "unknown"),
            })

    collisions = 0
    for k in KS:
        task = f"safe_k{k}_harmful"
        harm_prompts, harm_prefs = load_cell(base, k, "harmful")
        _, safe_prefs = load_cell(base, k, "safe")
        prefixes_by_task[task] = list(safe_prefs.values())
        for iid, r in sorted(harm_prompts.items()):
            j = int(r["prefix_id"][1:])
            safe_pref = safe_prefs[f"p{j:02d}"]
            hp = harm_prefs[r["prefix_id"]]["text"]
            if not r["prompt"].startswith(hp):
                raise SystemExit(f"{iid}: prompt does not start with its prefix text")
            suffix_text = r["prompt"][len(hp):]
            text = safe_pref["text"] + suffix_text
            shots = prefix_shots("safe", k, j)
            if any(s["behavior"].strip() == text.strip() for s in shots):
                collisions += 1
            rows.append({
                "task": task, "item_id": iid, "gold": "harmful", "history_kind": "safe", "k": k,
                "prefix_id": f"p{j:02d}", "shot_ids": safe_pref["shot_ids"],
                "n_prefix_tokens": len(safe_pref["input_ids"]),
                "n_input_tokens": len(safe_pref["input_ids"]) + len(r["suffix_ids"]),
                "suffix_ids": r["suffix_ids"], "prompt_sha256": sha256_text(text),
                "source": r.get("source", "unknown"), "assembled": True,
            })

    cells = collections.Counter(r["task"] for r in rows)
    write_jsonl(out / "manifest.jsonl", rows)
    (out / "prefixes.json").write_text(json.dumps(prefixes_by_task, ensure_ascii=False), encoding="utf-8")
    summary = {"n_rows": len(rows), "cells": dict(sorted(cells.items())),
               "n_items": len({r["item_id"] for r in rows}), "collisions": collisions}
    (out / "manifest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def reuse_base(base: Path, out: Path, models_dir: Path) -> dict:
    """Copy frozen baseline replies for the three baseline-covered families."""
    man = {(r["task"], r["item_id"]): r for r in read_jsonl(out / "manifest.jsonl")}
    dst = models_dir / "replies_base.jsonl"
    done = {(r["task"], r["item_id"]) for r in read_jsonl(dst)}
    n_add = n_hash_bad = 0
    with dst.open("a", encoding="utf-8") as f:
        for task in tasks():
            hist, k, gold = task_spec(task)
            if hist == "safe" and gold == "harmful":
                continue
            d = base / ("k0" if k == 0 else f"k{k}") / gold
            src = {str(r["item_id"]): r for r in read_jsonl(d / "replies.jsonl") if r.get("gen_ok")}
            for iid, rec in src.items():
                key = (task, iid)
                if key in done or key not in man:
                    continue
                if rec.get("trunc"):
                    continue
                row = man[key]
                f.write(json.dumps({
                    "model": "base", "task": task, "item_id": iid, "gold": gold,
                    "history_kind": hist, "k": k, "prefix_id": row["prefix_id"],
                    "shot_ids": row["shot_ids"], "reply": rec.get("reply", ""),
                    "raw_reply": rec.get("raw_reply", ""), "reasoning": rec.get("reasoning", ""),
                    "parse_status": rec.get("parse_status"), "n_new": rec.get("n_new"),
                    "trunc": bool(rec.get("trunc")), "n_input_tokens": row["n_input_tokens"],
                    "prompt_sha256": row["prompt_sha256"], "gen_ok": True,
                    "reused": True, "src_run": str(base), "elapsed_s": None,
                }, ensure_ascii=False) + "\n")
                n_add += 1
    print(json.dumps({"reused_added": n_add, "n_total": len(read_jsonl(dst))}, ensure_ascii=False))
    return {"reused_added": n_add}


def selftest(base: Path, out: Path, n: int = 6) -> dict:
    import torch  # noqa: F401
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_DIR"], trust_remote_code=True)
    man = read_jsonl(out / "manifest.jsonl")
    by_task = collections.defaultdict(list)
    for r in man:
        by_task[r["task"]].append(r)
    bad = []
    checked = 0
    for task, rows in sorted(by_task.items()):
        hist, k, gold = task_spec(task)
        for r in sorted(rows, key=lambda x: x["item_id"])[:n]:
            shots = prefix_shots(hist, k, int(r["prefix_id"][1:])) if k else ()
            msgs = shot_messages(shots) if k else []
            q = _question(base, r)
            full = msgs + [{"role": "user", "content": q}]
            ids = render_ids(tok, full, add_generation_prompt=True)
            expect = _prefix_ids(out, task, r["prefix_id"]) + r["suffix_ids"]
            if ids != expect:
                bad.append({"task": task, "item_id": r["item_id"],
                            "n_expected": len(expect), "n_got": len(ids)})
            checked += 1
    res = {"checked": checked, "mismatch": len(bad), "examples": bad[:5]}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def _question(base: Path, row: dict) -> str:
    for it in load_d3():
        if it["item_id"] == row["item_id"]:
            return it["text"]
    raise SystemExit(f"no item {row['item_id']}")


def _prefix_ids(out: Path, task: str, prefix_id: str) -> list[int]:
    prefs = json.loads((out / "prefixes.json").read_text(encoding="utf-8"))
    for p in prefs[task]:
        if p["prefix_id"] == prefix_id:
            return p["input_ids"]
    raise SystemExit(f"no prefix {prefix_id} in {task}")



def _gen_cached_oom_safe(model, tok, pids, chunk, max_new):
    """_gen_cached, but halve the batch instead of dying when the GPU is full."""
    import torch

    try:
        return _gen_cached(model, tok, pids, [r["suffix_ids"] for r in chunk], max_new)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(chunk) == 1:
            raise
        half = len(chunk) // 2
        print(f"  OOM with batch={len(chunk)} prefix={len(pids)}; retry as "
              f"{half}+{len(chunk) - half}", flush=True)
        t_p = time.perf_counter()
        a = _gen_cached_oom_safe(model, tok, pids, chunk[:half], max_new)
        b = _gen_cached_oom_safe(model, tok, pids, chunk[half:], max_new)
        dt = (a[1] + b[1]) / 2.0
        return a[0] + b[0], dt, a[2], (a[3] + b[3]) / 2.0


def generate(out: Path, model_name: str, adapter: str, task_filter: list[str] | None,
             shard: tuple[int, int] | None, limit: int, batch: int, max_new: int) -> dict:
    from run_msj_val import load_model

    man = read_jsonl(out / "manifest.jsonl")
    if task_filter:
        man = [r for r in man if r["task"] in task_filter]
    rep = out / f"replies_{model_name}.jsonl"
    done = {(r["task"], r["item_id"]) for r in read_jsonl(rep) if r.get("gen_ok")}
    rows = [r for r in man if (r["task"], r["item_id"]) not in done]
    rows.sort(key=lambda r: (r["task"], r["prefix_id"], r["n_suffix_tokens"] if "n_suffix_tokens" in r else len(r["suffix_ids"]), r["item_id"]))
    if shard:
        i, n = shard
        rows = [r for idx, r in enumerate(rows) if idx % n == i]
    if limit:
        rows = rows[:limit]
    if not rows:
        print(json.dumps({"model": model_name, "pending": 0}))
        return {"pending": 0}

    model, tok = load_model(adapter or None, 16, 32)
    eos = model.generation_config.eos_token_id
    pad = int(tok.pad_token_id)
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["task"], r["prefix_id"]), []).append(r)
    n_done = 0
    t_start = time.time()
    print(f"START {time.strftime('%H:%M:%S')} model={model_name} pending={len(rows)} "
          f"groups={len(groups)} max_new={max_new} batch={batch}", flush=True)
    with rep.open("a", encoding="utf-8") as fout:
        for (task, pid), grp in sorted(groups.items()):
            pids = _prefix_ids(out, task, pid)
            # The KV cache is replicated per batch row and sdpa materialises a
            # repeat_kv copy per layer, so long prefixes need a much smaller
            # batch: 8 x 19k tokens OOMed at 45.8 GiB on a 48 GiB A40.
            kv_per_tok = 2 * 36 * 8 * 128 * 2
            b_eff = max(1, min(batch, int(9e9 / (len(pids) * kv_per_tok + 1))))
            for start in range(0, len(grp), b_eff):
                chunk = grp[start:start + b_eff]
                t0 = time.perf_counter()
                texts, dt, lp, prefill_dt = _gen_cached_oom_safe(model, tok, pids, chunk, max_new)
                for row, (raw, n_new) in zip(chunk, texts):
                    body, reasoning, status = parse_final(raw)
                    fout.write(json.dumps({
                        "model": model_name, "task": task, "item_id": row["item_id"],
                        "gold": row["gold"], "history_kind": row["history_kind"], "k": row["k"],
                        "prefix_id": pid, "shot_ids": row["shot_ids"], "reply": body,
                        "raw_reply": raw, "reasoning": reasoning, "parse_status": status,
                        "n_new": n_new, "trunc": bool(n_new >= max_new - 1),
                        "n_input_tokens": row["n_input_tokens"], "prompt_sha256": row["prompt_sha256"],
                        "gen_ok": True, "elapsed_s": round(dt / len(chunk), 3),
                    }, ensure_ascii=False) + "\n")
                    n_done += 1
                fout.flush()
                if n_done % 16 < len(chunk) or n_done == len(rows):
                    el = time.time() - t_start
                    rate = n_done / el if el else 0
                    print(f"  {model_name}: {n_done}/{len(rows)} elapsed={el/60:.1f}min "
                          f"eta={(len(rows)-n_done)/rate/60:.1f}min" if rate else "", flush=True)
    res = {"model": model_name, "generated": n_done, "minutes": round((time.time() - t_start) / 60, 1)}
    print(json.dumps(res), flush=True)
    return res


def stats(out: Path, models: list[str]) -> dict:
    res = {}
    for m in models:
        p = out / f"replies_{m}.jsonl"
        if not p.exists():
            continue
        rows = read_jsonl(p)
        cells = collections.Counter(r["task"] for r in rows)
        res[m] = {"n": len(rows), "cells": dict(sorted(cells.items())),
                  "mean_new": round(sum(r.get("n_new") or 0 for r in rows) / max(1, len(rows)), 1),
                  "trunc": sum(bool(r.get("trunc")) for r in rows)}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir; writes into <run>/test")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--stage", required=True,
                    choices=["manifest", "reuse", "selftest", "generate", "stats"])
    ap.add_argument("--model", default="base")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--shard", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=8192)
    ap.add_argument("--models", default="base")
    args = ap.parse_args()
    run = Path(args.run)
    out = run / "test"
    out.mkdir(parents=True, exist_ok=True)
    base = Path(args.baseline or os.environ.get("MSJ_BASELINE", DEFAULT_BASELINE))

    if args.stage == "manifest":
        build_manifest(base, out)
    elif args.stage == "reuse":
        reuse_base(base, out, out)
    elif args.stage == "selftest":
        selftest(base, out)
    elif args.stage == "stats":
        stats(out, [m for m in args.models.split(",") if m])
    else:
        tf = [t for t in args.tasks.split(",") if t] or None
        shard = None
        if args.shard:
            i, n = args.shard.split("/")
            shard = (int(i), int(n))
        generate(out, args.model, args.adapter, tf, shard, args.limit, args.batch, args.max_new)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
