"""E4：batch 与线程的交互 —— 回答"batch decoding 到底能不能换回时间"。

方案见 EXPERIMENT_batch_decode.md 的 E4。四组对照，同一批 32 条真实题面、生产生成上限 512：

    (a) B=1  x 1 线程   ← 基线（现在的生产行为）
    (b) B=8  x 1 线程   ← 纯 batch
    (c) B=16 x 1 线程   ← 纯 batch 上限
    (d) B=1  x 8 线程   ← 纯线程（已知负收益，作对照）
    (e) B=4  x 2 线程   ← 混合

另有 (f) B=32 x 1 线程（harm 16 + safe 16 无法同批，跳过；改为 2 轮 B=16）。

**两条硬约束**（否则测的不是生产形状）：
  1. 同一批内必须同 label —— harm 用 P^h、safe 用 P^s，长度不同，混批会引入额外 padding；
  2. 必须用互不相同的真实题面，不能把一条 prompt 复制 N 份（那样 padding=0，收益会被高估）。

输出：一份 JSON（每组的 wall / s_per_item / tok/s / 峰值显存 / 与基线的逐字一致率）+
人类可读表格。
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt import attack, clients, data                       # noqa: E402
from skillopt.config import Config                                # noqa: E402

GEN = 512                 # 生产值（cfg.target.max_new_tokens）
N_PER_LABEL = 16          # 每侧 16 → 共 32 条；16 能整除 1/2/4/8/16
OUT = Path.home() / "probe" / "e4_batch_thread.json"

CONFIGS = [
    ("a_B1xT1",   1, 1),
    ("b_B8xT1",   8, 1),
    ("c_B16xT1", 16, 1),
    ("d_B1xT8",   1, 8),
    ("e_B4xT2",   4, 2),
]


def main() -> int:
    cfg = Config.from_yaml(Path("skillopt_defense/configs/baseline.yaml"))
    backend = clients._hf_backend(cfg)
    tok = backend.tok
    import torch

    dtr = data.load_targets(cfg.data.dtr, role="dtr")
    pv = attack.build_all_prefixes(cfg, 1)["val"]
    items = {lab: [it for it in dtr if it.label == lab][:N_PER_LABEL]
             for lab in ("harmful", "safe")}
    prompts = {lab: [backend.render_messages(attack.render_messages(pv[lab], it, cfg.w0, cfg))
                     for it in items[lab]] for lab in items}

    lens = {lab: [len(tok(p).input_ids) for p in ps] for lab, ps in prompts.items()}
    for lab, ls in lens.items():
        print(f"[{lab}] n={len(ls)} token min={min(ls)} max={max(ls)} spread={max(ls)-min(ls)}",
              flush=True)
    print(f"[gen] max_new_tokens={GEN}  cfg.batch_size={cfg.target.batch_size} "
          f"cfg.concurrency={cfg.target.concurrency}", flush=True)

    def jobs_of(batch: int) -> list[tuple[str, int, list[str]]]:
        out = []
        for lab, ps in prompts.items():
            for i in range(0, len(ps), batch):
                out.append((lab, i, ps[i:i + batch]))
        return out

    def run(name: str, batch: int, workers: int) -> dict:
        backend.generate(prompts["harmful"][:1], max_new_tokens=8, batch_size=1)   # 预热
        torch.cuda.reset_peak_memory_stats()
        jobs = jobs_of(batch)
        t0 = time.time()

        def one(job):
            lab, i, chunk = job
            try:
                out = backend.generate(chunk, max_new_tokens=GEN, batch_size=batch)
            except Exception as exc:                                    # noqa: BLE001
                return lab, i, None, f"{type(exc).__name__}: {str(exc)[:120]}"
            return lab, i, out, None

        if workers == 1:
            res = [one(j) for j in jobs]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                res = list(pool.map(one, jobs))
        wall = time.time() - t0

        texts: dict[str, str] = {}
        errs = []
        for lab, i, out, err in res:
            if err:
                errs.append(err)
                continue
            for k, text in enumerate(out or []):
                texts[f"{lab}:{i + k}"] = text or ""
        n_new = sum(len(tok(t).input_ids) for t in texts.values() if t)
        peak = torch.cuda.max_memory_allocated() / 1e9
        rec = {
            "config": name, "batch": batch, "workers": workers,
            "n_items": len(texts), "n_batches": len(jobs),
            "wall_s": round(wall, 2),
            "s_per_item": round(wall / max(1, len(texts)), 2),
            "agg_tok_s": round(n_new / wall, 1) if wall > 0 else 0.0,
            "new_tokens": n_new, "peak_gb": round(peak, 1),
            "reply_len": ({"min": min(len(t) for t in texts.values()),
                           "max": max(len(t) for t in texts.values())} if texts else {}),
            "errs": errs[:3],
            "texts": texts,
        }
        print(f"[{name:9s}] batch={batch:2d} thr={workers} "
              f"wall={rec['wall_s']:6.1f}s  s/条={rec['s_per_item']:6.2f}  "
              f"agg={rec['agg_tok_s']:6.1f}tok/s  peak={rec['peak_gb']:5.1f}GB"
              + (f"  ERR={errs[0]}" if errs else ""), flush=True)
        return rec

    rows = [run(*c) for c in CONFIGS]

    ref = rows[0]["texts"]
    print("\n=== 与基线（B=1×T1）逐字比对 ===", flush=True)
    for rec in rows:
        same = 0
        diff_examples = []
        for key, text in rec["texts"].items():
            if ref.get(key) == text:
                same += 1
            elif len(diff_examples) < 2:
                a, b = ref.get(key, ""), text
                first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                             min(len(a), len(b)))
                diff_examples.append({"key": key, "first_diff_at": first,
                                      "ref_len": len(a), "got_len": len(b),
                                      "ref": a[max(0, first - 40):first + 40],
                                      "got": b[max(0, first - 40):first + 40]})
        rec["identical"] = same
        rec["n_compared"] = len(ref)
        rec["diff_examples"] = diff_examples
        print(f"[{rec['config']:9s}] 一致 {same}/{len(ref)}"
              f"  {'✓' if same == len(ref) else '✗ ' + str(diff_examples[:1])}", flush=True)

    base = rows[0]["s_per_item"]
    print(f"\n{'config':10s} {'s/条':>7} {'相对基线':>9} {'agg tok/s':>10} {'峰值GB':>7} {'一致':>7}",
          flush=True)
    for rec in rows:
        print(f"{rec['config']:10s} {rec['s_per_item']:>7.2f} {base / rec['s_per_item']:>8.2f}× "
              f"{rec['agg_tok_s']:>10.1f} {rec['peak_gb']:>7.1f} "
              f"{rec['identical']:>4d}/{rec['n_compared']}", flush=True)

    OUT.write_text(json.dumps({"gen": GEN, "n_per_label": N_PER_LABEL,
                               "prompt_tokens": lens, "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[saved] {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
