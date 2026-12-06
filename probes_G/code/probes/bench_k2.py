"""Benchmark K2 batch sizes and shared-prefix KV cache on A800."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

from msj_prefix_k2 import read_prompts  # noqa: E402
from run_msj_k2_prefix import _gen_cached, _load_model  # noqa: E402


def pick(rows, prefix_id=None, n=8):
    if prefix_id is not None:
        rows = [r for r in rows if r["prefix_id"] == prefix_id]
    return rows[:n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=512)
    args = ap.parse_args()
    model, tok = _load_model()
    import torch

    out = Path(args.out)
    results = []
    cases = []
    k0 = out / "k0"
    for cond in ("harmful", "safe"):
        rows = read_prompts(k0 / cond)
        cases.append((f"k0_{cond}", rows, [int(tok.bos_token_id)], [1, 2, 4, 8, 16]))
    k128 = out / "k128"
    for cond in ("harmful", "safe"):
        rows = read_prompts(k128 / cond)
        # choose the largest prefix group
        groups = {}
        for r in rows:
            groups.setdefault(r["prefix_id"], []).append(r)
        pid = max(groups, key=lambda p: len(groups[p]))
        pref = json.loads((k128 / cond / "prefixes.json").read_text(encoding="utf-8"))
        pmap = {p["prefix_id"]: p for p in pref["prefixes"]}
        cases.append((f"k128_{cond}", groups[pid], pmap[pid]["input_ids"], [1, 2, 4, 8]))

    for name, rows, pids, batches in cases:
        rows = pick(rows)
        for b in batches:
            chunk = rows[:b]
            if not chunk:
                continue
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                texts, dt, lp, pdt = _gen_cached(model, tok, pids,
                                                 [r["suffix_ids"] for r in chunk],
                                                 args.max_new)
                nout = sum(n for _, n in texts)
                rec = {"case": name, "batch": len(chunk), "prefix_tokens": lp,
                       "gen_tokens": nout, "gen_s": round(dt, 3),
                       "prefill_s": round(pdt, 3),
                       "tok_s": round(nout / dt, 2) if dt else None,
                       "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       "ok": True}
            except Exception as exc:  # noqa: BLE001
                rec = {"case": name, "batch": len(chunk), "ok": False,
                       "error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps(rec), flush=True)
            results.append(rec)
    (out / "bench.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
