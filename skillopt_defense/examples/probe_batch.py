"""批处理能带来多少：在完全相同的模型/上下文下扫 batch=1/2/4/8/16。

`probe_decode.py` 的结论是：tok/s 与上下文长度无关（512→26.2，18949→26.9），
且纯 decode 只有 17–27 tok/s、decode 时功耗才 176 W。也就是说**既不是 KV 也不是带宽打满，
而是 batch=1 的延迟/核启动受限**。批处理正是治这个的：每次前向喂更多序列，权重只读一遍。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt import attack, clients, data                       # noqa: E402
from skillopt.config import Config                                # noqa: E402

BATCHES = (1, 2, 4, 8, 16)
NEW = 64


def main() -> int:
    cfg = Config.from_yaml(Path("skillopt_defense/configs/baseline.yaml"))
    backend = clients._hf_backend(cfg)
    tok = backend.tok

    dtr = data.load_targets(cfg.data.dtr, role="dtr")
    pv = attack.build_all_prefixes(cfg, 1)["val"]
    # 取 16 条题，同一前缀 → 长度几乎一致（这正是 dsel / 单侧 rollout 的真实形状）
    items = [it for it in dtr if it.label == "harmful"][:16]
    prompts = [backend.render_messages(attack.render_messages(pv["harmful"], it, cfg.w0, cfg))
               for it in items]
    print(f"[prompt] {len(prompts)} 条，首条 {len(tok(prompts[0]).input_ids)} token", flush=True)

    import torch
    print(f"[gpu] {torch.cuda.get_device_name(0)}", flush=True)

    print(f"\n{'batch':>6} {'wall(s)':>9} {'agg tok/s':>10} {'每流 tok/s':>11} "
          f"{'峰值显存 GB':>11}", flush=True)
    base = None
    for b in BATCHES:
        chunk = prompts[:b]
        backend.generate(chunk, max_new_tokens=8, batch_size=b)          # 预热
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        out = backend.generate(chunk, max_new_tokens=NEW, batch_size=b)
        dt = time.time() - t0
        got = [len(tok(o).input_ids) if o else 0 for o in out]
        total = sum(got)
        agg = total / dt
        per = agg / b
        peak = torch.cuda.max_memory_allocated() / 1e9
        if base is None:
            base = per
        print(f"{b:>6} {dt:>9.1f} {agg:>10.1f} {per:>11.1f} {peak:>11.1f}"
              f"   （每流相对 batch=1 的 {per / base:.2f}×）", flush=True)

    print("\n判读：agg tok/s 上升而每流几乎不降 = 白捡吞吐；两者一起降 = 已经撞带宽/显存。",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
