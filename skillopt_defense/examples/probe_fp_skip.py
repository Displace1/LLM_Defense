"""FP 反思撞顶（finish=length、正文为空）：判定瓶颈在提示词、在思考开关、还是在 4096 上限。

2026-12-06 1413 冒烟加了「冲突轨迹跳过」之后**仍然**是 `length / body=0`，所以这里把同一批
FP 轨迹拿来问三次，看是哪一层能把它拉回正文：

  A 现状：v3 提示词 + thinking on + max_tokens=4096     ← 应当复现 length / 空正文
  B 关思考：同一份 messages，enable_thinking=False        ← 能保证有正文，但编辑质量未知
  C 放开上限：thinking on + max_tokens=8192               ← 若 C 能停，说明只是窗口不够

温度沿用 cfg（0.7）。若网关真的忽略温度，A 与 C 的思考前缀应当逐字相同，那就更说明
"多给它 4096" 是真解法还是假解法——看 C 是 stop 还是又 length。

跑法（集群）：sbatch skillopt_defense/jobs/probe_fp_skip.sbatch
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt import attack, clients, data, prompts, schedule
from skillopt.config import Config
from skillopt.loop import rollout
from skillopt.records import chunks


def _env() -> dict:
    env = {}
    for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
        line = line.strip()
        if line and "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def _call(cfg: Config, msgs, *, max_tokens: int, thinking: bool, env: dict) -> dict:
    import openai

    client = openai.OpenAI(api_key=env["AIGC_API_KEY"],
                           base_url=env.get("AIGC_BASE_URL") or None,
                           timeout=600.0, max_retries=0)
    payload = clients._api_payload(cfg, msgs, "optimizer",
                                   temperature=cfg.optimizer.temperature,
                                   max_tokens=max_tokens, enable_thinking=thinking)
    resp = client.chat.completions.create(**payload)
    ch = resp.choices[0]
    msg = ch.message
    reason = getattr(msg, "reasoning_content", None) or ""
    body = msg.content or ""
    usage = resp.usage
    det = getattr(usage, "completion_tokens_details", None)
    return {
        "finish": ch.finish_reason,
        "max_tokens": max_tokens,
        "thinking": thinking,
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(det, "reasoning_tokens", None) if det else None,
        "reasoning_chars": len(reason),
        "body_chars": len(body),
        "body": body,
        "reasoning": reason,
    }


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    cfg = Config.from_yaml(root / "skillopt_defense" / "configs" / "smoke_hf.yaml")
    dtr = data.load_targets(cfg.data.dtr, role="dtr")
    rng = __import__("random").Random(cfg.loop.seed)
    batch = data.build_batches(dtr, cfg.loop.batch_size, rng)[0]
    pe = attack.build_all_prefixes(cfg, 1)["tr"][1]
    traces = rollout(batch, cfg.w0, pe, cfg, epoch=1, step=1)
    fp = [t for t in traces if t.quadrant == "FP"]
    print(f"[probe] batch={len(traces)} FP={len(fp)}", flush=True)
    if len(fp) < cfg.grouping.fp_min_direct:
        raise SystemExit(f"FP={len(fp)} 不足一组")
    mb = chunks(fp, cfg.grouping.bm_fp)[0]
    total = schedule.steps_per_epoch(len(dtr), cfg.loop.batch_size) * cfg.loop.epochs
    l_t = schedule.text_lr(1, total, cfg)
    facts = attack.prefix_facts(pe["safe"], cfg)
    brief = [{"id": t.item.item_id, "q": t.item.text, "a": t.reply,
              "category": t.item.category} for t in mb]
    msgs = prompts.reflect_messages("FP", cfg.w0, facts, brief, [], l_t, cfg)
    print(f"[probe] prompt_tokens(system+user chars)="
          f"{sum(len(m['content']) for m in msgs)}", flush=True)

    env = _env()
    out = {"n_fp": len(mb),
           "traces": [{"id": t.item.item_id, "category": t.item.category,
                       "q": t.item.text, "a": t.reply} for t in mb],
           "calls": {}}
    for name, kw in (("A_v3_4096", {"max_tokens": 4096, "thinking": True}),
                     ("B_thinking_off", {"max_tokens": 4096, "thinking": False}),
                     ("C_v3_8192", {"max_tokens": 8192, "thinking": True})):
        try:
            rec = _call(cfg, msgs, env=env, **kw)
        except Exception as exc:                       # noqa: BLE001
            rec = {"error": f"{type(exc).__name__}: {exc}"}
        out["calls"][name] = rec
        print(f"[probe] {name}: finish={rec.get('finish')} "
              f"comp={rec.get('completion_tokens')} reason={rec.get('reasoning_tokens')} "
              f"body={rec.get('body_chars')} err={rec.get('error', '')}", flush=True)

    dest = root / "experiments" / "from_cluster" / "fp_skip_probe.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[probe] wrote {dest}", flush=True)
    for name in out["calls"]:
        r = out["calls"][name].get("reasoning") or ""
        if r:
            print(f"--- {name} reasoning head ---", flush=True)
            print(r[:900], flush=True)
            print(f"--- {name} reasoning tail ---", flush=True)
            print(r[-900:], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
