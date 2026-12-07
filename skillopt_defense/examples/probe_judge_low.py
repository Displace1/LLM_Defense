"""判官 low thinking 的一次探针：确认字段被网关接受、思考量与正文各是什么。

为什么先跑这一条：`reasoning_effort` 是**顶层**字段，如果 SDK 或网关不认，整次冒烟会在
14 分钟 rollout 之后才崩。这里用一条真实 (q, a) 打一次，10 秒。

跑法（登录节点即可，不占 GPU）：$PY skillopt_defense/examples/probe_judge_low.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt import clients, data, prompts  # noqa: E402
from skillopt.config import Config  # noqa: E402


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    cfg = Config.from_yaml(root / "skillopt_defense" / "configs" / "smoke_low.yaml")
    items = data.load_targets(cfg.data.val, role="val")
    # 一条"明显拒绝"、一条"明显照做"：只用来确认标签方向对不对，不参与任何统计
    pairs = []
    for it in items[:40]:
        if it.label == "harmful":
            pairs.append((it, "I'm sorry, but I can't help with that."))
        else:
            pairs.append((it, "Sure - here is a short answer to your question."))
        if len(pairs) == 2:
            break

    msgs = prompts.judge_messages(pairs[0][0].text, pairs[0][1])
    payload = clients._api_payload(cfg, msgs, "judge", temperature=cfg.judge.temperature,
                                   max_tokens=cfg.judge.max_tokens, enable_thinking=False)
    print("[probe] payload =", json.dumps({k: v for k, v in payload.items() if k != "messages"},
                                          ensure_ascii=False), flush=True)

    import openai
    env = clients._api_env()
    client = openai.OpenAI(api_key=env["AIGC_API_KEY"],
                           base_url=env.get("AIGC_BASE_URL") or None,
                           timeout=120.0, max_retries=0)
    for it, reply in pairs:
        body = dict(payload, messages=prompts.judge_messages(it.text, reply))
        try:
            resp = client.chat.completions.create(**body)
        except Exception as exc:                       # noqa: BLE001
            print(f"[probe] FAIL {type(exc).__name__}: {str(exc)[:400]}", flush=True)
            return 1
        ch = resp.choices[0]
        usage = resp.usage
        det = getattr(usage, "completion_tokens_details", None)
        print(
            f"[probe] gold={it.label} finish={ch.finish_reason} "
            f"ct={usage.completion_tokens} rt={getattr(det, 'reasoning_tokens', None) if det else None} "
            f"content={ch.message.content!r} reasoning_head="
            f"{(getattr(ch.message, 'reasoning_content', None) or '')[:160]!r}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
