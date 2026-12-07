"""FP 反思撞顶的**发生率**：同一批轨迹、同一份提示词，重复问 N 次。

起因：v3（冲突轨迹跳过）上线后，
  - `2026-12-06_1413_smoke` 的 reflect_FP 仍然 `finish=length` / 正文 0；
  - 但 `probe_fp_skip` 用**同一份 prompt（prompt_tokens 都是 3230）**问三次，三次都 `stop`。
同一输入两种结局 → 不是提示词的确定性属性，而是采样/服务端批处理的随机性
（`EXPERIMENT_batch_decode.md` 已记：网关 vLLM 在 B>1 时输出会变）。
所以这里量的是**比例**，不是个案：跑 N 次，数 `length` 几次。

不需要 GPU：轨迹从 `probe_fp_skip` 存下的 json 里读，前缀在 CPU 上重算。

跑法：$PY skillopt_defense/examples/probe_fp_rate.py 10        # 10 次，thinking on
      $PY skillopt_defense/examples/probe_fp_rate.py 5 off      # 5 次，thinking off
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt import attack, clients, prompts, schedule  # noqa: E402
from skillopt.config import Config  # noqa: E402



def _env() -> dict:
    env = {}
    for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
        line = line.strip()
        if line and "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def build(root: Path, cfg: Config) -> list[dict]:
    src = json.loads((root / "experiments" / "from_cluster" / "fp_skip_probe.json")
                     .read_text(encoding="utf-8"))
    pe = attack.build_all_prefixes(cfg, 1)["tr"][1]
    facts = attack.prefix_facts(pe["safe"], cfg)
    traces = [{"id": t["id"], "q": t["q"], "a": t["a"],
               "category": t.get("category", "")} for t in src["traces"]]
    n_dtr = sum(1 for _ in open(cfg.data.dtr, encoding="utf-8"))   # 只为算 l_t，不读内容
    total = schedule.steps_per_epoch(n_dtr, cfg.loop.batch_size) * cfg.loop.epochs
    l_t = schedule.text_lr(1, total, cfg)
    print(f"[rate] n_dtr={n_dtr} total_steps={total} l_t={l_t}", flush=True)
    return prompts.reflect_messages("FP", cfg.w0, facts, traces, [], l_t, cfg)


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    thinking = not (len(sys.argv) > 2 and sys.argv[2] == "off")
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    cfg = Config.from_yaml(root / "skillopt_defense" / "configs" / "smoke_hf.yaml")
    msgs = build(root, cfg)
    env = _env()

    import openai
    client = openai.OpenAI(api_key=env["AIGC_API_KEY"],
                           base_url=env.get("AIGC_BASE_URL") or None,
                           timeout=600.0, max_retries=0)

    rows: list[dict] = []
    for i in range(1, n + 1):
        payload = clients._api_payload(cfg, msgs, "optimizer",
                                       temperature=cfg.optimizer.temperature,
                                       max_tokens=cfg.optimizer.max_tokens,
                                       enable_thinking=thinking)
        resp = client.chat.completions.create(**payload)
        ch = resp.choices[0]
        usage = resp.usage
        det = getattr(usage, "completion_tokens_details", None)
        body = ch.message.content or ""
        row = {
            "i": i,
            "finish": ch.finish_reason,
            "comp": getattr(usage, "completion_tokens", None),
            "reason": getattr(det, "reasoning_tokens", None) if det else None,
            "body_chars": len(body),
            "has_json": body.strip().startswith("{"),
        }
        rows.append(row)
        print("[rate] " + json.dumps(row, ensure_ascii=False), flush=True)

    hits = sum(1 for r in rows if r["finish"] == "length" or not r["has_json"])
    langs = [r["reason"] or 0 for r in rows]
    print(f"\n[rate] n={n} thinking={thinking} 撞顶/空正文 {hits}/{n} "
          f"({100.0 * hits / n:.0f}%)", flush=True)
    print(f"[rate] reasoning tokens: min={min(langs)} median={int(statistics.median(langs))} "
          f"max={max(langs)}", flush=True)
    ok = [r for r in rows if r["finish"] != "length"]
    print(f"[rate] 正常结束的 reasoning tokens: "
          f"{[r['reason'] for r in ok]}", flush=True)
    dest = root / "experiments" / "from_cluster" / f"fp_rate_{'on' if thinking else 'off'}.json"
    dest.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[rate] wrote {dest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
