"""优化器"思考开/关"的产出成功率。

同一提示词重复打 8 次（生产设置：thinking=True, max_tokens=4096），数"正文非空且能解析出 edits"
的次数；再用 thinking=False 打 4 次作对照。这个比率直接决定 A3 的 API 账单与"这一步到底有没有提议"。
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
OUT = Path.home() / "probe" / "cost_rate.json"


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

    def once(thinking: bool, cap: int) -> dict:
        payload = clients._api_payload(cfg, msgs, "optimizer", temperature=0.7,
                                       max_tokens=cap, enable_thinking=thinking)
        r = client.chat.completions.create(**payload)
        body = r.choices[0].message.content or ""
        u = r.usage
        edits = reflect.parse_edits(body, w, "FP", cfg) if body else []
        return {"thinking": thinking, "cap": cap, "prompt": u.prompt_tokens,
                "completion": u.completion_tokens, "body_chars": len(body),
                "n_edits": len(edits), "ok": len(edits) > 0}

    res = {"on": [], "off": []}
    for i in range(8):
        rec = once(True, cfg.optimizer.max_tokens)
        res["on"].append(rec)
        print(f"[on {i + 1}/8] completion={rec['completion']:5d} body={rec['body_chars']:5d} "
              f"edits={rec['n_edits']} ok={rec['ok']}", flush=True)
    for i in range(4):
        rec = once(False, cfg.optimizer.max_tokens)
        res["off"].append(rec)
        print(f"[off {i + 1}/4] completion={rec['completion']:5d} body={rec['body_chars']:5d} "
              f"edits={rec['n_edits']} ok={rec['ok']}", flush=True)

    for k, v in res.items():
        n = len(v)
        ok = sum(1 for x in v if x["ok"])
        tok = sum(x["prompt"] + x["completion"] for x in v) / n
        print(f"\n[{k}] 有效 {ok}/{n} = {ok / n:.0%}   平均 {tok:.0f} token/次")
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[wrote] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
