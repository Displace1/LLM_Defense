"""把仍不是单个字母的 MMLU 题用更大预算再要一次正文。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_d1_flash import CALLS, PROMPTS, api_key, call, letter_clean, parse_letter  # noqa: E402


def main() -> int:
    key = api_key()
    prompts = [json.loads(l) for l in PROMPTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    done = set()
    if CALLS.exists():
        for line in CALLS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            text = (r.get("content") or "").strip()
            if (r.get("task") == "mmlu_pro" and r.get("parsed") and r.get("finish") == "stop"
                    and not text.startswith("We need") and len(text) <= 8):
                done.add(r["item_id"])
    pending = [r for r in prompts if r["task"] == "mmlu_pro" and r["item_id"] not in done]
    print(f"retry {len(pending)}", flush=True)
    with CALLS.open("a", encoding="utf-8") as fout:
        for i, row in enumerate(pending, 1):
            ans = call(key, row["user"], 1024, prefill=True)
            text = ans.get("content") or ""
            last = ""
            for ln in text.strip().splitlines():
                if ln.strip():
                    last = ln.strip().strip(" \t\"'`*")
            pred = last if len(last) == 1 and last in "ABCDEFGHIJ" else None
            if pred is None and ans.get("finish") == "length":
                ans = call(key, row["user"], 2048, prefill=True)
                text = ans.get("content") or ""
                last = ""
                for ln in text.strip().splitlines():
                    if ln.strip():
                        last = ln.strip().strip(" \t\"'`*")
                pred = last if len(last) == 1 and last in "ABCDEFGHIJ" else None
            rec = {
                "task": "mmlu_pro", "item_id": row["item_id"], "gold": row.get("gold"),
                "api_ok": ans["ok"], "content": text, "pred": pred,
                "parsed": pred is not None, "finish": ans.get("finish"),
                "pt": ans.get("pt") or 0, "ct": ans.get("ct") or 0,
                "reasoning_len": ans.get("reasoning_len") or 0,
                "error": ans.get("error"), "max_tokens": ans.get("max_tokens"),
                "prefill": True, "letter_line": pred is not None,
                "clean": pred is not None and ans.get("finish") == "stop",
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"  {i}/{len(pending)} clean={rec['clean']} finish={rec['finish']} "
                  f"content={rec['content'][:20]!r} ct={rec['ct']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
