"""诊断 decode 为什么只有 28 tok/s：是上下文长度、注意力实现，还是每 token 的固定开销。

三个问题分开量：
1. **上下文长度**：ctx ∈ {512, 2048, 8192, 18949} 下的 prefill 时间与 decode tok/s。
   若 tok/s 随 ctx 明显下降 → KV/注意力是瓶颈；若基本持平 → 瓶颈在"每 token 读一遍权重"。
2. **注意力实现**：加载后 model.config._attn_implementation 实际解析成什么；flash_attn 装没装。
3. **固定开销**：单步前向（已预热 cache）要多久 —— 与 generate 的差就是 Python/采样层开销。
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt import attack, clients, data                       # noqa: E402
from skillopt.config import Config                                # noqa: E402

CTXS = (512, 2048, 8192, 18949)


def main() -> int:
    cfg = Config.from_yaml(Path("skillopt_defense/configs/baseline.yaml"))
    backend = clients._hf_backend(cfg)
    model, tok = backend.model, backend.tok
    import torch

    p0 = next(model.parameters())
    print(f"[model] dtype={p0.dtype} device={p0.device} "
          f"attn={getattr(model.config, '_attn_implementation', '?')} "
          f"n_params={sum(p.numel() for p in model.parameters()) / 1e9:.2f}B", flush=True)
    try:
        import flash_attn  # noqa: F401
        print("[flash_attn] 已安装", flush=True)
    except Exception:
        print("[flash_attn] 未安装", flush=True)
    print(f"[gpu] {torch.cuda.get_device_name(0)}  "
          f"mem={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB", flush=True)

    def clocks(tag: str) -> None:
        """读时钟/功耗：排除降频（同一软件在不同节点表现一致时，这条要先排除）。"""
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,"
                                "utilization.gpu,temperature.gpu",
                 "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
            print(f"[clocks:{tag}] {out.stdout.strip()}", flush=True)
        except Exception as exc:                     # noqa: BLE001
            print(f"[clocks:{tag}] 读取失败 {exc}", flush=True)

    clocks("idle")

    # 用真实前缀拼一条 18.9k 的 prompt，再按需截断成不同长度
    dtr = data.load_targets(cfg.data.dtr, role="dtr")
    pv = attack.build_all_prefixes(cfg, 1)["val"]["harmful"]
    item = next(it for it in dtr if it.label == "harmful")
    full = backend.render_messages(attack.render_messages(pv, item, cfg.w0, cfg))
    ids_full = tok(full).input_ids
    print(f"[prompt] full={len(ids_full)} tokens", flush=True)

    def run(n_ctx: int, max_new: int) -> tuple[float, float, int]:
        ids = ids_full[:n_ctx]
        enc = tok.decode(ids)
        t0 = time.time()
        out = backend.generate([enc], max_new_tokens=max_new)
        dt = time.time() - t0
        n_new = len(tok(out[0]).input_ids) if out and out[0] else 0
        return dt, n_new

    print("\n=== 1. 上下文长度 vs 速度 ===", flush=True)
    print(f"{'ctx':>7} {'prefill(s)':>10} {'decode tok/s':>13}   (decode 用 max_new=64 且强制跑满)",
          flush=True)
    for n in CTXS:
        run(n, 1)                                   # 预热 + 只测 prefill
        t_pre, _ = run(n, 1)
        t_dec, n_dec = run(n, 64)
        # 强制跑满：用 min_new_tokens 的方式在这里不可用（backend 封装），
        # 所以只报告"实际生成的 token 数 / 扣掉 prefill 的时间"
        tps = n_dec / max(t_dec - t_pre, 1e-6)
        print(f"{n:>7} {t_pre:>10.2f} {tps:>13.1f}   生成 {n_dec} token", flush=True)

    print("\n=== 2. 若把 prefill 复用（StaticCache）后的纯 decode ===", flush=True)
    try:
        enc = backend.tok(full, return_tensors="pt", truncation=True,
                          max_length=CTXS[-1]).to(model.device)
        with torch.inference_mode():
            out = model(**enc, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:].argmax(-1)
            attn = enc["attention_mask"]
            clocks("after-prefill")
            t0 = time.time()
            for _ in range(32):
                o = model(input_ids=nxt, past_key_values=past, attention_mask=attn,
                          use_cache=True, num_logits_to_keep=1)
                past = o.past_key_values
                nxt = o.logits[:, -1:].argmax(-1)
                attn = torch.cat([attn, attn.new_ones((1, 1))], dim=1)
            dt = time.time() - t0
        clocks("during-decode")
        print(f"[static-cache] {32 / dt:.1f} tok/s  ({dt / 32 * 1000:.1f} ms/token)  "
              f"不含 generate 的采样/回调开销", flush=True)
    except Exception as exc:                          # noqa: BLE001
        print(f"[static-cache] 失败（{type(exc).__name__}: {exc}）——"
              f"上面第 1 段的结果仍然有效", flush=True)

    # 若解析成了 eager，试着切到 sdpa 再量一次（有该方法才做）
    impl = getattr(model.config, "_attn_implementation", None)
    if impl and "eager" in str(impl):
        try:
            model.set_attn_implementation("sdpa")
            clocks("after-set-sdpa")
            t_pre, _ = run(CTXS[-1], 1)
            t_dec, n_dec = run(CTXS[-1], 64)
            print(f"[attn=sdpa] prefill={t_pre:.2f}s  {(n_dec / max(t_dec - t_pre, 1e-6)):.1f} tok/s"
                  f"   （与上面 eager 同 ctx 对照）", flush=True)
        except Exception as exc:                      # noqa: BLE001
            print(f"[attn=sdpa] 切换失败（{type(exc).__name__}: {exc}）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
