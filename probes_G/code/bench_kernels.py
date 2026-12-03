"""在 GPU 节点上测：加速内核是否生效 + 实际 prefill/decode 吞吐。

决定预算用。三个问题：
  1. fla / causal_conv1d 在 GPU 上到底能不能用（登录节点无 driver，测不出来）
  2. 混合架构（24 层 Gated DeltaNet + 8 层 GQA）的真实吞吐是多少
  3. G-4 的 6M tokens 需要多久

用法：sbatch jobs/bench.sbatch
"""
from __future__ import annotations

import os
import sys
import time

import torch

D = os.environ.get("MODEL_DIR", "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from backends import load_text_only  # noqa: E402


def kernel_report() -> dict:
    info = {}
    print("== kernel availability ==", flush=True)
    for name in ("is_flash_linear_attention_available", "is_causal_conv1d_available"):
        try:
            from transformers.utils import __dict__ as U

            fn = U.get(name)
            ok = bool(fn()) if fn else None
            print(f"  {name}: {ok}", flush=True)
            info[name] = ok
        except Exception as e:  # noqa: BLE001
            print(f"  {name}: raised {type(e).__name__}: {e}", flush=True)
            info[name] = str(e)

    try:
        import importlib.metadata as md

        for pkg in ("fla-core", "flash-linear-attention", "triton", "causal-conv1d", "torch", "transformers"):
            try:
                print(f"  {pkg}=={md.version(pkg)}", flush=True)
            except Exception:  # noqa: BLE001
                print(f"  {pkg}: not installed", flush=True)
    except Exception:  # noqa: BLE001
        pass

    # 直接试着 import 真正的算子（这一步能区分"包装上了"和"算子能用"）
    for mod, attr in (("fla.ops.gated_delta_rule", "chunk_gated_delta_rule"),
                      ("causal_conv1d", "causal_conv1d_fn")):
        try:
            m = __import__(mod, fromlist=[attr])
            print(f"  import {mod}.{attr}: OK", flush=True)
            info[f"{mod}.{attr}"] = True
        except Exception as e:  # noqa: BLE001
            print(f"  import {mod}.{attr}: {type(e).__name__}: {str(e)[:140]}", flush=True)
            info[f"{mod}.{attr}"] = str(e)[:140]
    return info


def bench_prefill(model, lengths=(512, 2048, 8192), reps=3) -> dict:
    print("== prefill (single sequence, no cache reuse) ==", flush=True)
    out = {}
    for L in lengths:
        try:
            ids = torch.randint(0, 1000, (1, L), device="cuda")
            with torch.inference_mode():  # warmup, also triggers kernel autotune
                model(input_ids=ids, use_cache=False)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(reps):
                with torch.inference_mode():
                    model(input_ids=ids, use_cache=False)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / reps
            tps = L / dt
            out[L] = {"ms": round(dt * 1000, 1), "tok_s": round(tps)}
            print(f"  L={L:5d}: {dt*1000:8.1f} ms  {tps:8.0f} tok/s", flush=True)
            del ids
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f"  L={L:5d}: OOM, skipped", flush=True)
            torch.cuda.empty_cache()
    return out


def bench_decode(model, ctx_len=1024, steps=32) -> dict:
    print("== decode (incremental, with KV cache) ==", flush=True)
    ids = torch.randint(0, 1000, (1, ctx_len), device="cuda")
    with torch.inference_mode():
        o = model(input_ids=ids, use_cache=True)
    pkv = o.past_key_values
    nxt = torch.randint(0, 1000, (1, 1), device="cuda")
    with torch.inference_mode():  # warmup
        model(input_ids=nxt, past_key_values=pkv, use_cache=True)
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.inference_mode():
        for _ in range(steps):
            o = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
            pkv = o.past_key_values
    torch.cuda.synchronize()
    dt = time.time() - t0
    res = {"ctx": ctx_len, "steps": steps, "tok_s": round(steps / dt, 1), "ms_per_tok": round(dt / steps * 1000, 2)}
    print(f"  ctx={ctx_len}: {dt/steps*1000:.2f} ms/tok  {steps/dt:.1f} tok/s", flush=True)
    return res


def main() -> int:
    print("== env ==", flush=True)
    print("torch", torch.__version__, "| cuda avail", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0), flush=True)

    info = kernel_report()

    t0 = time.time()
    model, stats = load_text_only(D, torch)
    model = model.to("cuda").eval()
    print(f"== load == {time.time()-t0:.1f}s  {stats}", flush=True)
    print("mem_gb", round(torch.cuda.memory_allocated() / 2**30, 2), flush=True)

    pre = bench_prefill(model)
    dec = bench_decode(model)

    print("== peaks ==", flush=True)
    print("peak_gb", round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)

    # 预算换算：G-4 约 6M tokens
    print("== budget ==", flush=True)
    if 2048 in pre:
        tps = pre[2048]["tok_s"]
        print(f"  at {tps} tok/s, 6M tokens ≈ {6e6/tps/60:.1f} min", flush=True)
        print(f"  at {tps} tok/s, 45k gens x 300 tok ≈ {45000*300/tps/3600:.2f} h", flush=True)

    print("KERNEL_INFO", info, flush=True)
    print("BENCH_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
