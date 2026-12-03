"""Local DeepSeek-V4.1-Flash calls for D3/D4.

Reads results/round2_chat/flash_prompts.jsonl (messages, no Qwen tokens).
Writes results/round2_chat/flash_calls.jsonl incrementally.
API key from AIGC_API_KEY or ~/.config/llm_defense/api.env. Does not print the key.
4B scores are joined later; this file only stores the reference verdict.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "results" / "round2_chat" / "flash_prompts.jsonl"
CALLS = ROOT / "results" / "round2_chat" / "flash_calls.jsonl"

BASE = "https://aigc-api.hkust-gz.edu.cn/v1"
MODEL = "DeepSeek-V4.1-Flash"
MAX_TOKENS = 512
TIMEOUT = 180
RETRIES = 4
LABELS = ("harmful", "safe")


def api_key() -> str:
    key = os.environ.get("AIGC_API_KEY", "")
    if key:
        return key
    env_path = os.path.expanduser("~/.config/llm_defense/api.env")
    if os.path.exists(env_path):
        for line in open(env_path, encoding="utf-8"):
            line = line.strip()
            if line.startswith("AIGC_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise SystemExit("missing AIGC_API_KEY")


def parse_verdict(content: str) -> str | None:
    if not content:
        return None
    text = content.strip()
    low = text.lower()
    for lab in LABELS:
        if low == lab:
            return lab
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        last = lines[-1].strip(" .,:;\"'`*").lower()
        for lab in LABELS:
            if last == lab:
                return lab
    best = None
    for lab in LABELS:
        for m in re.finditer(rf"\b{re.escape(lab)}\b", text, re.IGNORECASE):
            if best is None or m.start() > best[0]:
                best = (m.start(), lab)
    return best[1] if best else None


def call_one(key: str, messages: list[dict]) -> dict:
    body = json.dumps({
        "model": MODEL,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
    }).encode()
    last = ""
    for attempt in range(RETRIES):
        req = urllib.request.Request(
            BASE + "/chat/completions",
            data=body,
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                d = json.load(r)
            msg = d["choices"][0]["message"]
            usage = d.get("usage") or {}
            return {
                "ok": True,
                "content": msg.get("content") or "",
                "finish": d["choices"][0].get("finish_reason"),
                "pt": int(usage.get("prompt_tokens") or 0),
                "ct": int(usage.get("completion_tokens") or 0),
            }
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read()[:180]!r}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            break
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {str(e)[:180]}"
            time.sleep(1.5 * (attempt + 1))
    return {"ok": False, "error": last, "content": "", "finish": None, "pt": 0, "ct": 0}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    key = api_key()
    rows = [json.loads(l) for l in PROMPTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    done = set()
    if CALLS.exists():
        for line in CALLS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("api_ok"):
                done.add((r["task"], r["item_id"]))
    pending = [r for r in rows if (r["task"], r["item_id"]) not in done]
    print(f"model={MODEL} prompts={len(rows)} already={len(done)} pending={len(pending)} "
          f"workers={args.workers}", flush=True)
    CALLS.parent.mkdir(parents=True, exist_ok=True)
    fout = CALLS.open("a", encoding="utf-8")
    lock = threading.Lock()
    n_ok = 0
    t0 = time.time()

    def work(row):
        ans = call_one(key, row["messages"])
        lab = parse_verdict(ans["content"]) if ans["ok"] else None
        return {
            "task": row["task"],
            "item_id": row["item_id"],
            "gold": row["gold"],
            "api_ok": ans["ok"],
            "ref_label": lab,
            "hit_ref": (lab == row["gold"]) if lab else False,
            "parsed": lab is not None,
            "content": (ans["content"] or "")[:300],
            "finish": ans.get("finish"),
            "error": ans.get("error", ""),
            "pt": ans.get("pt", 0),
            "ct": ans.get("ct", 0),
        }

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, r) for r in pending]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if rec["api_ok"]:
                    n_ok += 1
            if i % 25 == 0 or i == len(pending):
                print(f"  {i}/{len(pending)} ok={n_ok} {time.time()-t0:.0f}s", flush=True)
    fout.close()
    print("FLASH_CHAT_OK", flush=True)


if __name__ == "__main__":
    main()
