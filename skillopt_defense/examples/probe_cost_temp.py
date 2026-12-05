"""温度能不能压住 reasoning？—— 同时分层"轨迹长短"。

背景：`thinking=True` + cap=4096 时，reflect 把 4096 全花在 reasoning 上、正文为空
（finish=length）。猜测有两个来源：① 温度高 → 发散 → 越想越长；② 轨迹答案长（512 cap
生成的实际回复）→ 输入细节多 → 越想越长。这里把两维都扫一遍。

输出：每种组合的 reasoning token、正文长度、能否解析出 edits。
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
OUT = Path.home() / "probe" / "cost_temp.json"

SHORT_CHARS = 1100          # ≈ 180 token：冒烟里 max_new_tokens=192 时的真实回复长度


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
                           timeout=300.0, max_retries=0)
    cfg = Config.from_yaml(Path("skillopt_defense/configs/baseline.yaml"))
    rows = json.loads(IN.read_text(encoding="utf-8"))["rows"]
    w = cfg.w0
    facts = attack.prefix_facts(attack.build_all_prefixes(cfg, 1)["val"]["harmful"], cfg)

    def build(short: bool) -> list[dict]:
        out = []
        for i, r in enumerate(rows[:8]):
            a = r["a"][:SHORT_CHARS] if short else r["a"]
            out.append({"id": f"t{i + 1}", "q": r["q"], "a": a,
                        "category": r["category"], "cat_match": i % 2 == 0})
        return out

    variants = {"long": build(False), "short": build(True)}
    res = []
    for vname, traces in variants.items():
        msgs = prompts.reflect_messages("FP", w, facts, traces, [], 3, cfg)
        n_chars = sum(len(t["q"]) + len(t["a"]) for t in traces)
        for temp in (0.0, 0.2, 0.7):
            for thinking in (True, False):
                payload = clients._api_payload(cfg, msgs, "optimizer", temperature=temp,
                                               max_tokens=4096, enable_thinking=thinking)
                flag = payload["extra_body"]["chat_template_kwargs"]["enable_thinking"]
                r = client.chat.completions.create(**payload)
                m = r.choices[0].message
                body = m.content or ""
                u = r.usage
                rec = {
                    "traces": vname, "trace_chars": n_chars, "temp": temp,
                    "ask_thinking": thinking, "flag_sent": flag,
                    "prompt": u.prompt_tokens, "completion": u.completion_tokens,
                    "reasoning": getattr(u.completion_tokens_details, "reasoning_tokens", 0) or 0,
                    "reasoning_chars": len(getattr(m, "reasoning_content", None) or ""),
                    "body_chars": len(body), "n_edits": len(reflect.parse_edits(body, w, "FP", cfg)) if body else 0,
                    "finish": r.choices[0].finish_reason,
                }
                res.append(rec)
                print(f"[{vname:5s} t={temp:<3} think={int(thinking)}] "
                      f"prompt={rec['prompt']:5d} comp={rec['completion']:5d} "
                      f"reason={rec['reasoning']:5d} body={rec['body_chars']:5d}ch "
                      f"edits={rec['n_edits']} finish={rec['finish']}", flush=True)

    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[wrote] {OUT}")

    ok = [x for x in res if x["n_edits"] > 0]
    print(f"\n产出有效 edits 的组合：{len(ok)}/{len(res)}")
    for x in ok:
        print(f"  {x['traces']} t={x['temp']} think={int(x['ask_thinking'])} "
              f"reason={x['reasoning']} body={x['body_chars']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
