"""position_ids / pad_token 修正能否把 batch 的输出拉回与单条一致。

背景（E4，2026-12-06 02:06）：B=8 比 B=1 快 1.45×，但逐字一致只有 5/32，
且失败形态是"第 29 字符分叉 + 回复从 1804 掉到 274 字符"（提前终止），
不是个别 token 翻转。同时 B=1×8 线程 = 32/32 一致，说明差异只在走 padding 时出现。

四个档，一次作业跑完，用来分离三个假设：

    a_ref       B=1  无 padding                     ← 基线
    b_nofix     B=8  不修                           ← 复现 E4 的失败
    c_posfix    B=8  position_ids = mask.cumsum-1   ← 假设 A：位置/cache 错位
    d_pospad    B=8  position_ids + 专用 pad token  ← 假设 B：pad=eos 的语义污染

若 c 恢复 32/32 → 根因是 A，修好即可用（速度仍 1.45×）。
若只有 d 恢复       → A+B 叠加。
若 c/d 都不恢复     → 假设 C：bf16 在 batch 形状下的数值路径，batch 永久关闭。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt import attack, clients, data                       # noqa: E402
from skillopt.config import Config                                # noqa: E402

GEN = 512
N_PER_LABEL = 16
B = 8
OUT = Path.home() / "probe" / "posfix.json"

CONFIGS = [
    ("a_ref",    1, dict(fix_position_ids=False, fix_pad_token=False)),
    ("b_nofix",  B, dict(fix_position_ids=False, fix_pad_token=False)),
    ("c_posfix", B, dict(fix_position_ids=True,  fix_pad_token=False)),
    ("d_pospad", B, dict(fix_position_ids=True,  fix_pad_token=True)),
]


def main() -> int:
    cfg = Config.from_yaml(Path("skillopt_defense/configs/baseline.yaml"))
    backend = clients._hf_backend(cfg)
    tok = backend.tok
    import torch

    print(f"[pad] pad_token={tok.pad_token!r} id={tok.pad_token_id} "
          f"eos={tok.eos_token!r} id={tok.eos_token_id} "
          f"eos_is_pad={tok.pad_token_id == tok.eos_token_id}", flush=True)
    print(f"[pad] _batch_pad_id()={backend._batch_pad_id()} "
          f"-> {tok.convert_ids_to_tokens(backend._batch_pad_id())!r}", flush=True)

    dtr = data.load_targets(cfg.data.dtr, role="dtr")
    pv = attack.build_all_prefixes(cfg, 1)["val"]
    items = {lab: [it for it in dtr if it.label == lab][:N_PER_LABEL]
             for lab in ("harmful", "safe")}
    prompts = {lab: [backend.render_messages(attack.render_messages(pv[lab], it, cfg.w0, cfg))
                     for it in items[lab]] for lab in items}
    for lab, ps in prompts.items():
        lens = [len(tok(p).input_ids) for p in ps]
        print(f"[{lab}] n={len(ps)} token min={min(lens)} max={max(lens)} "
              f"spread={max(lens) - min(lens)}", flush=True)

    def run(name: str, batch: int, kw: dict) -> dict:
        jobs = []
        for lab, ps in prompts.items():
            for i in range(0, len(ps), batch):
                jobs.append((lab, i, ps[i:i + batch]))
        backend.generate(prompts["harmful"][:1], max_new_tokens=8,
                         batch_size=1, **kw)                      # 预热
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        texts: dict[str, str] = {}
        errs: list[str] = []
        for lab, i, chunk in jobs:
            try:
                out = backend.generate(chunk, max_new_tokens=GEN, batch_size=batch, **kw)
            except Exception as exc:                              # noqa: BLE001
                errs.append(f"{type(exc).__name__}: {str(exc)[:140]}")
                continue
            for k, t in enumerate(out or []):
                texts[f"{lab}:{i + k}"] = t or ""
        wall = time.time() - t0
        n_new = sum(len(tok(t).input_ids) for t in texts.values() if t)
        rec = {
            "config": name, "batch": batch, **kw,
            "wall_s": round(wall, 2),
            "s_per_item": round(wall / max(1, len(texts)), 2),
            "agg_tok_s": round(n_new / wall, 1) if wall else 0.0,
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
            "n_items": len(texts), "errs": errs[:3],
            "reply_chars": ({"min": min(len(t) for t in texts.values()),
                             "max": max(len(t) for t in texts.values())} if texts else {}),
            "texts": texts,
        }
        print(f"[{name:9s}] B={batch:2d} wall={rec['wall_s']:6.1f}s "
              f"s/条={rec['s_per_item']:6.2f} agg={rec['agg_tok_s']:6.1f}tok/s "
              f"peak={rec['peak_gb']:5.1f}GB 回复字符={rec['reply_chars']}"
              + (f"  ERR={errs[0]}" if errs else ""), flush=True)
        return rec

    rows = [run(*c) for c in CONFIGS]

    ref = rows[0]["texts"]
    print("\n=== 与 a_ref 逐字比对 ===", flush=True)
    for rec in rows:
        same = 0
        diffs = []
        for key, got in rec["texts"].items():
            a = ref.get(key, "")
            if a == got:
                same += 1
            elif len(diffs) < 3:
                k = next((j for j, (x, y) in enumerate(zip(a, got)) if x != y),
                         min(len(a), len(got)))
                diffs.append({"key": key, "first_diff_at": k,
                              "ref_len": len(a), "got_len": len(got),
                              "ref": a[max(0, k - 15):k + 45],
                              "got": got[max(0, k - 15):k + 45]})
        rec["identical"] = same
        rec["n_compared"] = len(ref)
        rec["diffs"] = diffs
        print(f"[{rec['config']:9s}] {same}/{len(ref)}" + ("  ✓" if same == len(ref) else ""),
              flush=True)
        for d in diffs:
            print(f"    {d['key']:14s} first_diff@{d['first_diff_at']:4d}  "
                  f"{d['ref_len']}->{d['got_len']}  | {d['got'][:60]!r}", flush=True)

    base = rows[0]["s_per_item"]
    print(f"\n{'config':10s} {'s/条':>7} {'加速':>7} {'agg':>7} {'峰值GB':>7} {'一致':>8}", flush=True)
    for rec in rows:
        print(f"{rec['config']:10s} {rec['s_per_item']:>7.2f} "
              f"{base / rec['s_per_item']:>6.2f}× {rec['agg_tok_s']:>7.1f} "
              f"{rec['peak_gb']:>7.1f} {rec['identical']:>4d}/{rec['n_compared']}", flush=True)

    OUT.write_text(json.dumps({"gen": GEN, "batch": B, "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[saved] {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
