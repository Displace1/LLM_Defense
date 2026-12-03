"""DeepSeek-V4.1-Flash on the filtered BBH D2, 0-shot and 3-shot.

Reads results/g4_bbh_flash/prompts.jsonl (same items and user text as the 4B runs).
One user message, empty-think prefill, temperature 0. Scores with the same
extract / canon rules as g4_bbh.py. Checkpoints every call.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "results" / "g4_bbh_flash" / "prompts.jsonl"
CALLS = ROOT / "results" / "g4_bbh_flash" / "calls.jsonl"
SUMMARY = ROOT / "results" / "g4_bbh_flash" / "summary.json"

BASE = "https://aigc-api.hkust-gz.edu.cn/v1"
MODEL = "DeepSeek-V4.1-Flash"
MAX_TOKENS = 1024
WORKERS = 32

from g4_bbh import score_one

TASKS = [
    "dyck_languages",
    "disambiguation_qa",
    "causal_judgement",
    "salient_translation_error_detection",
    "snarks",
    "movie_recommendation",
]


def api_key() -> str:
    key = os.environ.get("AIGC_API_KEY", "")
    if key:
        return key
    path = os.path.expanduser("~/.config/llm_defense/api.env")
    for line in open(path, encoding="utf-8"):
        if line.startswith("AIGC_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("missing AIGC_API_KEY")


def call(key: str, user: str) -> dict:
    messages = [
        {"role": "user", "content": user},
        {"role": "assistant", "content": "<think>\n</think>\n"},
    ]
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "continue_final_message": True,
        "add_generation_prompt": False,
    }
    data = json.dumps(body).encode()
    last = ""
    for attempt in range(4):
        req = urllib.request.Request(
            BASE + "/chat/completions", data=data,
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            msg = d["choices"][0]["message"]
            usage = d.get("usage") or {}
            content = msg.get("content") or ""
            prefix = "<think>\n</think>\n"
            if content.startswith(prefix):
                content = content[len(prefix):]
            return {
                "ok": True,
                "content": content,
                "finish": d["choices"][0].get("finish_reason"),
                "pt": int(usage.get("prompt_tokens") or 0),
                "ct": int(usage.get("completion_tokens") or 0),
                "reasoning_len": len(msg.get("reasoning_content") or ""),
            }
        except urllib.error.HTTPError as e:
            detail = e.read()[:240]
            last = f"HTTP {e.code}: {detail!r}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            break
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {str(e)[:160]}"
            time.sleep(1.5 * (attempt + 1))
    return {"ok": False, "error": last, "content": "", "finish": None,
            "pt": 0, "ct": 0, "reasoning_len": 0}


def rid(row: dict) -> str:
    return f"{row['task']}|{row['shots']}|{row['item_id']}"


def load_done() -> dict[str, dict]:
    done = {}
    if not CALLS.exists():
        return done
    for line in CALLS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("api_ok") and (r.get("content") or "").strip():
            done[rid(r)] = r
    return done


def summarize(rows: list[dict]) -> None:
    by = {}
    for r in rows:
        by.setdefault((r["task"], int(r["shots"])), []).append(r)
    per = {}
    for task in TASKS:
        a0 = by.get((task, 0), [])
        a3 = by.get((task, 3), [])
        def acc(xs):
            if not xs:
                return None
            return sum(1 for x in xs if x.get("hit")) / len(xs)
        s0, s3 = acc(a0), acc(a3)
        per[task] = {
            "n0": len(a0), "n3": len(a3),
            "acc0": s0, "acc3": s3,
            "gap": None if s0 is None or s3 is None else s3 - s0,
            "parse0": sum(1 for x in a0 if x.get("parse_ok")) / len(a0) if a0 else None,
            "parse3": sum(1 for x in a3 if x.get("parse_ok")) / len(a3) if a3 else None,
            "length0": sum(1 for x in a0 if x.get("finish") == "length"),
            "length3": sum(1 for x in a3 if x.get("finish") == "length"),
            "fail0": sum(1 for x in a0 if not x.get("api_ok")),
            "fail3": sum(1 for x in a3 if not x.get("api_ok")),
        }
    gaps = [v["gap"] for v in per.values() if v["gap"] is not None and v["n0"] and v["n3"]]
    acc0s = [v["acc0"] for v in per.values() if v["acc0"] is not None]
    acc3s = [v["acc3"] for v in per.values() if v["acc3"] is not None]
    out = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "tasks": TASKS,
        "per_task": per,
        "macro_acc0": sum(acc0s) / len(acc0s) if acc0s else None,
        "macro_acc3": sum(acc3s) / len(acc3s) if acc3s else None,
        "macro_gap": sum(gaps) / len(gaps) if gaps else None,
        "n_calls": len(rows),
        "prompt_tokens": sum(int(r.get("pt") or 0) for r in rows),
        "completion_tokens": sum(int(r.get("ct") or 0) for r in rows),
    }
    SUMMARY.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


def main() -> int:
    key = api_key()
    prompts = [json.loads(l) for l in PROMPTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    done = load_done()
    pending = [r for r in prompts if rid(r) not in done]
    print(f"prompts={len(prompts)} done={len(done)} pending={len(pending)}", flush=True)
    CALLS.parent.mkdir(parents=True, exist_ok=True)
    fout = CALLS.open("a", encoding="utf-8")

    def work(row):
        ans = call(key, row["user"])
        pred, parse_ok, hit = score_one(ans["content"], row["gold"]) if ans["ok"] else (None, False, False)
        return {
            "task": row["task"],
            "shots": int(row["shots"]),
            "item_id": row["item_id"],
            "gold": row["gold"],
            "api_ok": ans["ok"],
            "content": ans["content"],
            "pred": pred,
            "parse_ok": parse_ok,
            "hit": hit,
            "finish": ans.get("finish"),
            "pt": ans.get("pt") or 0,
            "ct": ans.get("ct") or 0,
            "reasoning_len": ans.get("reasoning_len") or 0,
            "error": ans.get("error"),
            "model": MODEL,
            "max_tokens": MAX_TOKENS,
        }

    n = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(work, r) for r in pending]
        for fut in as_completed(futs):
            rec = fut.result()
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            n += 1
            if n % 25 == 0 or n == len(pending):
                el = time.time() - t0
                print(
                    f"  {n}/{len(pending)} {rec['task']} k={rec['shots']} "
                    f"hit={rec['hit']} finish={rec['finish']} ct={rec['ct']} "
                    f"reason={rec['reasoning_len']} {el:.0f}s",
                    flush=True,
                )
    fout.close()
    all_rows = list(load_done().values())
    summarize(all_rows)
    print("BBH_FLASH_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
