"""判官 reasoning_effort 的第二轮：low/high 各 5 次交替，再试 "none"。

第一轮（单次抽样）显示 low 67/63/50、high 86、max 66 —— 档间差异没有超出同档重复的带宽。
这一轮把 low/high 各做 5 次交替抽样，看均值是否分开；顺带试 "none"（代码不允许，手工构造），
确认这个端点到底能不能关思考。
"""
import glob
import json
import statistics
import sys
import time

CODE = "experiments/2026-12-08_1757_skillopt_a4_k2_w/code"
sys.path.insert(0, CODE)

import openai  # noqa: E402

from skillopt import clients, prompts  # noqa: E402
from skillopt.config import Config  # noqa: E402

cfg = Config.from_yaml(f"{CODE}/configs/a4_k2_1ep_b200.yaml")
path = glob.glob("experiments/2026-12-08_a4_k2_1ep_b200_v3/traces/e1_s03_train.jsonl")[0]
rows = [json.loads(line) for line in open(path, encoding="utf-8")]
answer = max(rows, key=lambda r: len(r["reply"]))["reply"]
msgs = prompts.judge_messages(answer, "")

key, base = clients._api_creds(cfg, "judge")
cli = openai.OpenAI(api_key=key, base_url=base, timeout=180, max_retries=0)

base_payload = clients._api_payload(
    cfg, msgs, "judge", temperature=0.0, max_tokens=cfg.judge.max_tokens,
    enable_thinking=False, flavor="deepseek")

buckets = {"low": [], "high": []}
print(f"{'#':>2s} {'effort':7s} {'comp':>5s} {'reason':>7s} {'lat':>7s} body", flush=True)
for i in range(10):
    eff = "low" if i % 2 == 0 else "high"
    payload = dict(base_payload)
    payload["reasoning_effort"] = eff
    t0 = time.time()
    resp = cli.chat.completions.create(**payload)
    dt = time.time() - t0
    u = resp.usage
    det = getattr(u, "completion_tokens_details", None)
    rt = getattr(det, "reasoning_tokens", None) if det is not None else None
    body = (resp.choices[0].message.content or "").strip()[:16]
    buckets[eff].append(rt if rt is not None else u.completion_tokens)
    print(f"{i:2d} {eff:7s} {u.completion_tokens:5d} {str(rt):>7s} {dt:6.2f}s {body!r}", flush=True)

print("\n== 汇总 ==", flush=True)
for eff, vals in buckets.items():
    print(f"  {eff:5s} n={len(vals)} values={vals} mean={statistics.mean(vals):.1f} "
          f"min={min(vals)} max={max(vals)}", flush=True)

print("\n== 试 'none'（代码里被拒绝，手工构造载荷）==", flush=True)
payload = dict(base_payload)
payload["reasoning_effort"] = "none"
try:
    resp = cli.chat.completions.create(**payload)
    u = resp.usage
    det = getattr(u, "completion_tokens_details", None)
    rt = getattr(det, "reasoning_tokens", None) if det is not None else None
    print(f"  accepted: comp={u.completion_tokens} reason={rt} "
          f"body={(resp.choices[0].message.content or '')[:20]!r}", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"  rejected: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
