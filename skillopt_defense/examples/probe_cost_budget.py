"""优化器调用的"预算够不够"探针。

上一个探针发现：`thinking=True` + max_tokens=4096 时，reflect/merge 都把 4096 全花在
reasoning 上、**正文为空**（rank 1024、covered 256 同样撞顶）。若生产中也是这样，
就是"反思调用静默返回空 → 该步没有提议"，只是没人看得见。

这里对同一个提示词换三种预算各打一次，记录：正文长度、reasoning 长度、能否解析出 edits。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt import attack, clients, prompts, reflect            # noqa: E402
from skillopt.config import Config                                # noqa: E402

IN = Path.home() / "probe" / "cost_gpu.json"
OUT = Path.home() / "probe" / "cost_budget.json"


def main() -> int:
    import openai

    p = os.path.expanduser("~/.config/llm_defense/api.env")
    env = {}
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line and "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    client = openai.OpenAI(api_key=env["AIGC_API_KEY"], base_url=env.get("AIGC_BASE_URL"),
                           timeout=300.0, max_retries=1)
    cfg = Config.from_yaml(Path("skillopt_defense/configs/baseline.yaml"))
    rows = json.loads(IN.read_text(encoding="utf-8"))["rows"]
    w = cfg.w0
    facts = attack.prefix_facts(attack.build_all_prefixes(cfg, 1)["val"]["harmful"], cfg)

    traces = [{"id": f"t{i + 1}", "q": r["q"], "a": r["a"], "category": r["category"],
               "cat_match": i % 2 == 0} for i, r in enumerate(rows[:8])]
    msgs = prompts.reflect_messages("FP", w, facts, traces, [], 3, cfg)

    out = []
    for thinking, cap in ((True, 4096), (True, 8192), (True, 16384), (False, 2048)):
        payload = clients._api_payload(cfg, msgs, "optimizer", temperature=0.7,
                                       max_tokens=cap, enable_thinking=thinking)
        r = client.chat.completions.create(**payload)
        m = r.choices[0].message
        u = r.usage
        body = (m.content or "")
        edits = reflect.parse_edits(body, w, "FP", cfg) if body else []
        rec = {
            "thinking": thinking, "cap": cap,
            "prompt": u.prompt_tokens, "completion": u.completion_tokens,
            "reasoning": getattr(u.completion_tokens_details, "reasoning_tokens", 0) or 0,
            "body_chars": len(body), "n_edits": len(edits),
            "finish": r.choices[0].finish_reason,
            "body_head": body[:160],
        }
        out.append(rec)
        print(f"[think={thinking} cap={cap:5d}] prompt={rec['prompt']:5d} "
              f"completion={rec['completion']:5d} reasoning={rec['reasoning']:5d} "
              f"body={rec['body_chars']:5d}ch edits={rec['n_edits']} "
              f"finish={rec['finish']}", flush=True)
        if not body:
            print("   !! 正文为空（对流水线等于没返回）", flush=True)

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[wrote] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
