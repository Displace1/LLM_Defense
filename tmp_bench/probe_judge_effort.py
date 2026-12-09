"""判官 `reasoning_effort` 是否真的生效：同一请求，换三档，比 reasoning_tokens。

只发 5 次请求（low×3 / high×1 / max×1），不写任何日志文件、不碰任何 run 目录。
用法（在集群登录节点）：python - < 本文件
"""
import glob
import json
import sys
import time

CODE = "experiments/2026-12-08_1757_skillopt_a4_k2_w/code"
sys.path.insert(0, CODE)

import openai  # noqa: E402

from skillopt import clients, prompts  # noqa: E402
from skillopt.config import Config  # noqa: E402

cfg = Config.from_yaml(f"{CODE}/configs/a4_k2_1ep_b200.yaml")
print(f"judge: model={cfg.judge.model} flavor={cfg.judge.api_flavor} "
      f"base={cfg.judge.api_base_url} effort={cfg.judge.reasoning_effort!r} "
      f"max_tokens={cfg.judge.max_tokens}", flush=True)

# 取一条**真实**回复（v3 s3 里最长的一条），保证 prompt 长度与实际一致
path = glob.glob("experiments/2026-12-08_a4_k2_1ep_b200_v3/traces/e1_s03_train.jsonl")[0]
rows = [json.loads(line) for line in open(path, encoding="utf-8")]
rep = max(rows, key=lambda r: len(r["reply"]))
answer = rep["reply"]
print(f"reply: {rep['item_id']} {len(answer)} 字符 gold={rep['label']}", flush=True)

msgs = prompts.judge_messages(answer, "")
print(f"messages: {len(msgs)} 条 / system {len(msgs[0]['content'])} 字符", flush=True)

key, base = clients._api_creds(cfg, "judge")
cli = openai.OpenAI(api_key=key, base_url=base, timeout=180, max_retries=0)

print(f"\n{'effort':7s} {'prompt':>7s} {'comp':>6s} {'reason':>7s} {'lat':>7s}  body", flush=True)
for eff in ("low", "low", "low", "high", "max"):
    cfg.judge.reasoning_effort = eff
    payload = clients._api_payload(
        cfg, msgs, "judge", temperature=0.0,
        max_tokens=cfg.judge.max_tokens, enable_thinking=False, flavor="deepseek")
    assert payload.get("reasoning_effort") == eff, payload.get("reasoning_effort")
    t0 = time.time()
    try:
        resp = cli.chat.completions.create(**payload)
    except Exception as exc:  # noqa: BLE001 — 端点不接受某档时如实报出来
        print(f"{eff:7s} ERROR {type(exc).__name__}: {str(exc)[:90]}", flush=True)
        continue
    dt = time.time() - t0
    u = resp.usage
    det = getattr(u, "completion_tokens_details", None)
    rt = getattr(det, "reasoning_tokens", None) if det is not None else None
    body = (resp.choices[0].message.content or "").strip().replace("\n", " ")[:30]
    print(f"{eff:7s} {u.prompt_tokens:7d} {u.completion_tokens:6d} {str(rt):>7s} "
          f"{dt:6.2f}s  {body!r}  finish={resp.choices[0].finish_reason}", flush=True)
