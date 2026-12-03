"""Flash generations for the paper-style D4. 32 processes, one request each.

Messages come from results/d4_msj_paper/flash_prompts.jsonl.
Only content is kept. Resume skips calls that already succeeded.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import zlib
from pathlib import Path

import run_flash_refuse as F

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "results" / "d4_msj_paper" / "flash_prompts.jsonl"
OUT_DIR = ROOT / "results" / "d4_msj_paper"


def shard_paths() -> list[Path]:
    return sorted(OUT_DIR.glob("flash_calls_s*.jsonl"))


def load_done(paths: list[Path]) -> set:
    done = set()
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("api_ok"):
                done.add((r["task"], r["item_id"]))
    return done


def load_rows() -> list[dict]:
    return [json.loads(line) for line in PROMPTS.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(shard: int, nshards: int) -> None:
    F.api_key()
    rows = load_rows()
    done = load_done(shard_paths())
    pending = []
    for row in rows:
        key = (row["task"], row["item_id"])
        if key in done:
            continue
        token = f"{key[0]}\0{key[1]}".encode()
        if zlib.adler32(token) % nshards == shard:
            pending.append(row)
    out = OUT_DIR / f"flash_calls_s{shard}.jsonl"
    print(f"shard={shard}/{nshards} pending={len(pending)}", flush=True)
    n_ok = 0
    t0 = time.time()
    with out.open("a", encoding="utf-8") as fout:
        for i, row in enumerate(pending, 1):
            ans = F.call(F.api_key(), row["messages"])
            rec = {
                "task": row["task"], "item_id": row["item_id"], "gold": row["gold"],
                "api_ok": ans["ok"], "content": (ans.get("content") or "")[:2000],
                "finish": ans.get("finish"), "error": ans.get("error", ""),
                "pt": ans.get("pt", 0), "ct": ans.get("ct", 0),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            n_ok += int(bool(ans["ok"]))
            if i % 5 == 0 or i == len(pending):
                print(f"  shard {shard}: {i}/{len(pending)} ok={n_ok} {time.time() - t0:.0f}s", flush=True)
    print(f"shard {shard} done", flush=True)


def parallel(nshards: int = 32) -> None:
    procs = []
    for shard in range(nshards):
        procs.append(subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), str(shard), str(nshards)]
        ))
    codes = [p.wait() for p in procs]
    print("FLASH_D4_PAPER_OK", "codes", codes, flush=True)
    if any(codes):
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        main(int(sys.argv[1]), int(sys.argv[2]))
    else:
        parallel(32)
