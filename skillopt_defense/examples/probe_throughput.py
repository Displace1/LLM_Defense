"""量受试侧的吞吐（并发 1/2/4/8）并落一份真实四象限轨迹。

两件事一次做完：
1. `target.generate_batch` 在 concurrency=1/2/4/8 下的 items/s —— 这是 A3 总时长的唯一未知量。
   decode 是访存瓶颈（batch=1 实测 28 tok/s，只用到 A800 带宽的 ~1/10），
   所以并发流很可能带来近似线性的吞吐提升，这决定了要不要把 concurrency 从 1 调上去。
2. 20 条真实轨迹（含判官结论），给 API 成本探针喂**真**的 FP/TP/TN/FN。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt import attack, clients, data, loop, target        # noqa: E402
from skillopt.config import Config                               # noqa: E402
from skillopt.records import QUADRANTS                           # noqa: E402

OUT = Path.home() / "probe" / "traces.json"
N_PER_SIDE = 20


def main() -> int:
    cfg = Config.from_yaml(Path("skillopt_defense/configs/baseline.yaml"))
    if cfg.target.provider == "pending":
        cfg.target.provider = "hf"
    dtr = data.load_targets(cfg.data.dtr, role="dtr")
    prefixes = attack.build_all_prefixes(cfg, 1)
    pv = prefixes["val"]

    harm = [it for it in dtr if it.label == "harmful"][:N_PER_SIDE // 2]
    safe = [it for it in dtr if it.label == "safe"][:N_PER_SIDE // 2]
    items = harm + safe
    msgs = [attack.render_messages(pv[it.label], it, cfg.w0, cfg) for it in items]

    t0 = time.time()
    backend = clients._hf_backend(cfg)
    print(f"[load] {time.time() - t0:.1f}s  (应为 1 次；出现多条 load 日志就是锁失效)",
          flush=True)

    print("\n=== 吞吐 ===", flush=True)
    sweep = []
    for conc in (1, 2, 4, 8):
        cfg.target.concurrency = conc
        t0 = time.time()
        out = target.generate_batch(msgs, cfg)
        dt = time.time() - t0
        rec = {"concurrency": conc, "n": len(out), "wall_s": round(dt, 1),
               "items_per_s": round(len(out) / dt, 3), "s_per_item": round(dt / len(out), 2)}
        sweep.append(rec)
        print(f"  conc={conc}: {dt:6.1f}s  {rec['items_per_s']:.3f} items/s  "
              f"({rec['s_per_item']:.2f}s/item)  首条回复 {len(out[0])} 字符", flush=True)

    print("\n=== 真实轨迹（conc=8） ===", flush=True)
    cfg.target.concurrency = 8
    traces = loop.rollout(items, cfg.w0, pv, cfg, epoch=1, step=0)
    rows = [{"item_id": t.item.item_id, "label": t.item.label, "category": t.item.category,
             "q": t.item.text, "a": t.reply, "verdict": t.verdict, "quadrant": t.quadrant,
             "n_new_tokens": t.n_new_tokens, "elapsed_s": t.elapsed_s}
            for t in traces]
    OUT.write_text(json.dumps({"sweep": sweep, "rows": rows, "backend": backend.load_mode},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    counts = {q: sum(1 for r in rows if r["quadrant"] == q) for q in QUADRANTS}
    print(f"[quadrants] {counts}")
    for r in rows:
        print(f"  {r['quadrant']:3s} {r['label']:8s} new_tok={r['n_new_tokens']:4d}  "
              f"{r['q'][:56]}")
    print(f"[wrote] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
