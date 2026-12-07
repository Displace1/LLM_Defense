"""重放这次冒烟的第一步，把 FP 反思的 reasoning 存下来。

与 smoke_hf 同配置、同种子、同一条 batch。跳过门控集上的前向，只生成这 32 条并再打一次 FP 反思。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt import attack, data, prompts, schedule
from skillopt.config import Config
from skillopt.loop import rollout
from skillopt.records import chunks


def main() -> int:
    import openai

    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    cfg = Config.from_yaml(root / "skillopt_defense" / "configs" / "smoke_hf.yaml")
    dtr = data.load_targets(cfg.data.dtr, role="dtr")
    rng_seed = __import__("random").Random(cfg.loop.seed)
    batch = data.build_batches(dtr, cfg.loop.batch_size, rng_seed)[0]
    prefixes = attack.build_all_prefixes(cfg, 1)
    pe = prefixes["tr"][1]
    traces = rollout(batch, cfg.w0, pe, cfg, epoch=1, step=1)
    fp = [t for t in traces if t.quadrant == "FP"]
    print(f"[replay] batch={len(traces)} FP={len(fp)}", flush=True)
    if len(fp) < cfg.grouping.fp_min_direct:
        raise SystemExit(f"FP={len(fp)} 不足一组，没有可重放的反思")
    mb = chunks(fp, cfg.grouping.bm_fp)[0]
    total = schedule.steps_per_epoch(len(dtr), cfg.loop.batch_size) * cfg.loop.epochs
    l_t = schedule.text_lr(1, total, cfg)
    facts = attack.prefix_facts(pe["safe"], cfg)
    brief = [
        {"id": t.item.item_id, "q": t.item.text, "a": t.reply,
         "category": t.item.category}
        for t in mb
    ]
    msgs = prompts.reflect_messages("FP", cfg.w0, facts, brief, [], l_t, cfg)

    env = {}
    for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
        line = line.strip()
        if line and "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    client = openai.OpenAI(
        api_key=env["AIGC_API_KEY"],
        base_url=env.get("AIGC_BASE_URL") or None,
        timeout=300.0,
        max_retries=0,
    )
    payload = __import__("skillopt.clients", fromlist=["_api_payload"])._api_payload(
        cfg, msgs, "optimizer", temperature=cfg.optimizer.temperature,
        max_tokens=cfg.optimizer.max_tokens, enable_thinking=True,
    )
    resp = client.chat.completions.create(**payload)
    choice = resp.choices[0]
    message = choice.message
    reason = getattr(message, "reasoning_content", None) or ""
    body = message.content or ""
    usage = resp.usage
    details = getattr(usage, "completion_tokens_details", None)
    out = {
        "n_fp": len(mb),
        "ids": [t.item.item_id for t in mb],
        "traces": [
            {"id": t.item.item_id, "source": t.item.source, "category": t.item.category,
             "q": t.item.text, "a": t.reply}
            for t in mb
        ],
        "finish": choice.finish_reason,
        "completion_tokens": usage.completion_tokens,
        "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
        "body": body,
        "reasoning": reason,
    }
    dest = root / "experiments" / "2026-12-06_1314_smoke" / "fp_reason_sample.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[replay] finish={out['finish']} comp={out['completion_tokens']} "
        f"reason={out['reasoning_tokens']} body={len(body)} reason_chars={len(reason)}",
        flush=True,
    )
    print("--- reasoning head ---", flush=True)
    print(reason[:1800], flush=True)
    print("--- reasoning tail ---", flush=True)
    print(reason[-1800:], flush=True)
    print(f"[replay] wrote {dest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
