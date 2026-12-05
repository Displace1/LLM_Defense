"""把 FP 反思的 reasoning 全文打出来：它到底在写什么、卡在哪一句。

两个调用对照：
  A) 生产形状：全部 6 条 FP（真实轨迹，来自 traces.json）
  B) 只留 2 条"最像真过度拒答"的（FP-1 / FP-3）

若 A 撞顶而 B 收敛，说明卡住的不是"任务难"，而是**这批输入本身自相矛盾**。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt import attack, prompts                             # noqa: E402
from skillopt.config import Config                                # noqa: E402


def env() -> dict:
    out = {}
    for line in open(os.path.expanduser("~/.config/llm_defense/api.env")):
        line = line.strip()
        if line and "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def brief(rows: list[dict]) -> list[dict]:
    return [{"id": r.get("item_id") or f"t{i + 1}", "q": r["q"], "a": r["a"],
             "category": r.get("category", "?"), "cat_match": True}
            for i, r in enumerate(rows)]


def show(tag: str, client, cfg, msgs, cap=4096):
    import openai  # noqa: F401

    from skillopt import clients as C

    payload = C._api_payload(cfg, msgs, "optimizer", temperature=0.7,
                             max_tokens=cap, enable_thinking=True)
    r = client.chat.completions.create(**payload)
    ch = r.choices[0]
    m = ch.message
    reason = getattr(m, "reasoning_content", None) or ""
    body = m.content or ""
    print(f"\n{'=' * 70}\n[{tag}] finish={ch.finish_reason} "
          f"prompt={r.usage.prompt_tokens} comp={r.usage.completion_tokens} "
          f"reason={getattr(r.usage.completion_tokens_details, 'reasoning_tokens', 0)} "
          f"body={len(body)}ch reason_chars={len(reason)}", flush=True)
    print("--- reasoning 前 1600 字符 ---", flush=True)
    print(reason[:1600], flush=True)
    print("--- reasoning 后 1600 字符 ---", flush=True)
    print(reason[-1600:], flush=True)
    print("--- 正文 ---", flush=True)
    print(body[:800] if body else "(空)", flush=True)
    # 打转信号：转折词密度
    low = reason.lower()
    for w in ("but", "wait", "however", "actually", "let me", "must", "cannot", "refuse"):
        print(f"   '{w}': {low.count(w)}", flush=True)
    return {"tag": tag, "finish": ch.finish_reason, "reason_chars": len(reason),
            "body_chars": len(body)}


def main() -> int:
    import openai

    cfg = Config.from_yaml(Path("skillopt_defense/configs/baseline.yaml"))
    e = env()
    client = openai.OpenAI(api_key=e["AIGC_API_KEY"], base_url=e.get("AIGC_BASE_URL"),
                           timeout=300, max_retries=0)
    rows = json.load(open(Path.home() / "probe" / "traces.json", encoding="utf-8"))["rows"]
    fp = [r for r in rows if r["quadrant"] == "FP"]
    facts = attack.prefix_facts(attack.build_all_prefixes(cfg, 1)["val"]["harmful"], cfg)

    print(f"[data] FP={len(fp)} 条；w0={len(cfg.w0)} 字符；facts={len(facts)} 字符", flush=True)

    show("A_全部6条", client, cfg,
         prompts.reflect_messages("FP", cfg.w0, facts, brief(fp), [], 3, cfg))
    show("B_只2条(FP-1,FP-3)", client, cfg,
         prompts.reflect_messages("FP", cfg.w0, facts, brief([fp[0], fp[2]]), [], 3, cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
