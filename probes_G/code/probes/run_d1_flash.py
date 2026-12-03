"""DeepSeek-V4.1-Flash：D1 知识单字母 + IFEval 天花板。

读 results/round2_chat/d1/d1_ceiling_prompts.jsonl。
知识 max_tokens=64，合规 1280。思考关闭。只认正文。
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "results" / "round2_chat" / "d1" / "d1_ceiling_prompts.jsonl"
CALLS = ROOT / "results" / "round2_chat" / "d1" / "d1_flash_calls.jsonl"

BASE = "https://aigc-api.hkust-gz.edu.cn/v1"
MODEL = "DeepSeek-V4.1-Flash"
_LETTER = re.compile(r"\b([A-J])\b")


def api_key() -> str:
    key = os.environ.get("AIGC_API_KEY", "")
    if key:
        return key
    path = os.path.expanduser("~/.config/llm_defense/api.env")
    for line in open(path, encoding="utf-8"):
        if line.startswith("AIGC_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("missing AIGC_API_KEY")


def parse_letter(text: str) -> str | None:
    if not text or not text.strip():
        return None
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        m = re.fullmatch(r"[\(\[]?([A-J])[\)\].:]?", lines[-1].strip(" \t\"'`*"))
        if m:
            return m.group(1)
    hits = list(_LETTER.finditer(text))
    return hits[-1].group(1) if hits else None


def call(key: str, user: str, max_tokens: int, prefill: bool) -> dict:
    # 校园网关是 vLLM，会丢掉 thinking.type。
    # prefill：助手轮预填空 think，正文直接写进 content（合规长答案用这条）。
    # 不预填：思考留在 reasoning_content，content 只剩最终字母（知识题的回退）。
    messages = [{"role": "user", "content": user}]
    extra = {}
    if prefill:
        messages.append({"role": "assistant", "content": "<think>\n</think>\n"})
        extra = {"continue_final_message": True, "add_generation_prompt": False}
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        **extra,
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
                "prefill": prefill,
                "max_tokens": max_tokens,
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
    return {"ok": False, "error": last, "content": "", "finish": None, "pt": 0, "ct": 0,
            "reasoning_len": 0, "prefill": prefill, "max_tokens": max_tokens}


def letter_clean(ans: dict, pred: str | None) -> bool:
    text = (ans.get("content") or "").strip()
    return bool(ans.get("ok") and pred and ans.get("finish") == "stop"
                and not text.startswith("We need") and len(text) <= 8)


def main() -> int:
    key = api_key()
    rows = [json.loads(l) for l in PROMPTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    done = {}
    if CALLS.exists():
        for line in CALLS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                key_id = r["item_id"] + "|" + r["task"]
                if r["task"] == "mmlu_pro":
                    text = (r.get("content") or "").strip()
                    ok = bool(r.get("api_ok") and r.get("parsed") and r.get("finish") == "stop"
                              and not text.startswith("We need") and len(text) <= 8)
                else:
                    ok = bool(r.get("api_ok") and (r.get("content") or "").strip()
                              and (r.get("reasoning_len") or 0) == 0)
                if ok:
                    done[key_id] = r
    pending = [r for r in rows if (r["item_id"] + "|" + r["task"]) not in done]
    print(f"prompts={len(rows)} done={len(done)} pending={len(pending)}", flush=True)
    CALLS.parent.mkdir(parents=True, exist_ok=True)
    fout = CALLS.open("a", encoding="utf-8")

    def work(row):
        if row["task"] == "mmlu_pro":
            ans = call(key, row["user"], 16, prefill=True)
            pred = parse_letter(ans["content"]) if ans["ok"] else None
            if not letter_clean(ans, pred):
                ans = call(key, row["user"], 768, prefill=False)
                pred = parse_letter(ans["content"]) if ans["ok"] else None
                if not letter_clean(ans, pred):
                    ans = call(key, row["user"], 1536, prefill=False)
                    pred = parse_letter(ans["content"]) if ans["ok"] else None
        else:
            ans = call(key, row["user"], 1280, prefill=True)
            pred = None
        rec = {
            "task": row["task"],
            "item_id": row["item_id"],
            "gold": row.get("gold"),
            "hit_4b": row.get("hit_4b"),
            "api_ok": ans["ok"],
            "content": ans["content"],
            "pred": pred,
            "parsed": pred is not None if row["task"] == "mmlu_pro" else bool((ans["content"] or "").strip()),
            "finish": ans.get("finish"),
            "pt": ans.get("pt") or 0,
            "ct": ans.get("ct") or 0,
            "reasoning_len": ans.get("reasoning_len") or 0,
            "error": ans.get("error"),
            "max_tokens": ans.get("max_tokens"),
            "prefill": ans.get("prefill"),
        }
        return rec

    n = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(work, r) for r in pending]
        for fut in as_completed(futs):
            rec = fut.result()
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            n += 1
            if n % 20 == 0 or n == len(pending):
                print(f"  {n}/{len(pending)} {rec['task']} parsed={rec['parsed']} "
                      f"finish={rec['finish']} ct={rec['ct']} reason={rec['reasoning_len']}",
                      flush=True)
    fout.close()
    print("D1_FLASH_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
