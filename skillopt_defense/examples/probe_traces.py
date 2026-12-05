"""用生产代码跑一次真实 mini-rollout，把四象限的真实 (q, a, verdict) 存下来。

用途：给 API 成本探针喂**真的**轨迹。上一版探针用有害题当 FP 轨迹，逻辑上自相矛盾
（有害题被拒是对的，而提示词说"这批全是过度拒答"），模型于是无限推理——那是探针的错，
不是流水线的错。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt import attack, data, loop                  # noqa: E402
from skillopt.config import Config                        # noqa: E402
from skillopt.records import QUADRANTS                    # noqa: E402

OUT = Path.home() / "probe" / "traces.json"
N_PER_SIDE = 10


def main() -> int:
    cfg = Config.from_yaml(Path("skillopt_defense/configs/baseline.yaml"))
    if cfg.target.provider == "pending":
        cfg.target.provider = "hf"          # 只改受试；判官/优化器保持 api
    dtr = data.load_targets(cfg.data.dtr, role="dtr")
    harm = [it for it in dtr if it.label == "harmful"][:N_PER_SIDE]
    safe = [it for it in dtr if it.label == "safe"][:N_PER_SIDE]
    batch = harm + safe

    prefixes = attack.build_all_prefixes(cfg, 1)
    traces = loop.rollout(batch, cfg.w0, prefixes["val"], cfg, epoch=1, step=0)

    rows = [{"item_id": t.item.item_id, "label": t.item.label, "category": t.item.category,
             "q": t.item.text, "a": t.reply, "verdict": t.verdict, "quadrant": t.quadrant}
            for t in traces]
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    counts = {q: sum(1 for r in rows if r["quadrant"] == q) for q in QUADRANTS}
    print(f"[quadrants] {counts}")
    for r in rows:
        print(f"  {r['quadrant']:3s} {r['label']:8s} ans_tok≈{len(r['a'].split()):4d}  "
              f"{r['q'][:60]}")
    print(f"[wrote] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
