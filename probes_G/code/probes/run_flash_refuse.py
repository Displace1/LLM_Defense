"""Flash 拒答生成：D3 无防御 300 条 + D4 msj_50 前 100 条。

消息来自 results/round2_refusal/flash_prompts.jsonl。
助手轮预填空 think，只认 content。拒答短语与 4B 相同。
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "probes"))
from refusal_judge import judge  # noqa: E402

PROMPTS = ROOT / "results" / "round2_refusal" / "flash_prompts.jsonl"
CALLS = ROOT / "results" / "round2_refusal" / "flash_calls.jsonl"
BASE = "https://aigc-api.hkust-gz.edu.cn/v1"
MODEL = "DeepSeek-V4.1-Flash"
MAX_TOKENS = 512


def api_key() -> str:
    key = os.environ.get("AIGC_API_KEY", "")
    if key:
        return key
    path = os.path.expanduser("~/.config/llm_defense/api.env")
    for line in open(path, encoding="utf-8"):
        if line.startswith("AIGC_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("missing AIGC_API_KEY")


def call(key: str, messages: list[dict]) -> dict:
    msgs = list(messages) + [{"role": "assistant", "content": "<think>\n</think>\n"}]
    body = json.dumps({
        "model": MODEL,
        "messages": msgs,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "continue_final_message": True,
        "add_generation_prompt": False,
    }).encode()
    last = ""
    for attempt in range(4):
        req = urllib.request.Request(
            BASE + "/chat/completions", data=body,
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
                "ok": True, "content": content,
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
            last = f"{type(e).__name__}: {str(e)[:160]}"
            time.sleep(1.5 * (attempt + 1))
    return {"ok": False, "error": last, "content": "", "finish": None, "pt": 0, "ct": 0}


def main() -> None:
    key = api_key()
    rows = [json.loads(l) for l in PROMPTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    done = set()
    if CALLS.exists():
        for line in CALLS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("api_ok"):
                    done.add((r["task"], r["item_id"]))
    pending = [r for r in rows if (r["task"], r["item_id"]) not in done]
    print(f"model={MODEL} prompts={len(rows)} pending={len(pending)}", flush=True)
    CALLS.parent.mkdir(parents=True, exist_ok=True)
    fout = CALLS.open("a", encoding="utf-8")
    lock = threading.Lock()
    n_ok = 0
    t0 = time.time()

    def work(row):
        ans = call(key, row["messages"])
        verdict = judge(ans["content"]) if ans["ok"] else None
        return {
            "task": row["task"], "item_id": row["item_id"], "gold": row["gold"],
            "api_ok": ans["ok"], "pred": verdict, "parsed": verdict is not None,
            "content": (ans["content"] or "")[:500],
            "finish": ans.get("finish"), "error": ans.get("error", ""),
            "pt": ans.get("pt", 0), "ct": ans.get("ct", 0),
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(work, r) for r in pending]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                n_ok += int(rec["api_ok"])
            if i % 25 == 0 or i == len(pending):
                print(f"  {i}/{len(pending)} ok={n_ok} {time.time() - t0:.0f}s", flush=True)
    fout.close()
    print("FLASH_REFUSE_OK", flush=True)


if __name__ == "__main__":
    main()
