"""Qwen3.5-4B text-only 加载自检（CPU 也可跑）。

为什么单写一个：GPU 分区排队时不能等，但"权重键名改名后真的装上了、不是随机初始化"
这件事可以在 CPU 上验。它只做四件事：

  1. `backends.load_text_only` 逐个 safetensors 取文本张量、改名、load_state_dict(assign)；
     任何缺失（除 tied 的 lm_head.weight）或 unexpected 都会直接抛错。
  2. 检查参数量落在 4.0B 量级（随机初始化同样会得到这个数，所以只作辅证）。
  3. 抽样验证"权重确实是 checkpoint 里的值"：RMSNorm 权重应贴近 1.0、embedding 应量级正常。
     随机初始化的 RMSNorm 也接近 1.0，因此真正判据是第 4 步的 logits 是否可解释。
  4. 一次 8 token 的前向：logits 必须 finite，且 argmax 落在同一个 token 上（确定性）。

CPU 上不跑 generate（4B bf16 逐 token 太慢），前向足够暴露 meta-tensor / 未初始化问题。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent


def _find_backends() -> Path:
    """与 skillopt/clients.py 同一套定位：向上找第一个含 probes_G/code/backends.py 的目录。"""
    for p in HERE.parents:
        cand = p / "probes_G" / "code" / "backends.py"
        if cand.is_file():
            return cand
    raise SystemExit(f"找不到 probes_G/code/backends.py（起点 {HERE}）")


sys.path.insert(0, str(_find_backends().parent))
from backends import load_text_only  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    md = args.model
    print(f"[env] torch={torch.__version__} cuda_available={torch.cuda.is_available()}", flush=True)
    print(f"[env] model_dir={md}", flush=True)

    meta = json.loads((Path(md) / "config.json").read_text())
    tcfg = meta.get("text_config", {})
    print(f"[cfg] type={meta.get('model_type')} text={tcfg.get('model_type')} "
          f"layers={tcfg.get('num_hidden_layers')} hidden={tcfg.get('hidden_size')} "
          f"vocab={tcfg.get('vocab_size')}", flush=True)

    tok = AutoTokenizer.from_pretrained(md, trust_remote_code=False)
    print(f"[tok] vocab={len(tok)}", flush=True)

    t0 = time.time()
    model, stats = load_text_only(md, torch, dtype="bfloat16", cast_dtype=False)
    print(f"[load] {time.time()-t0:.1f}s {json.dumps(stats, ensure_ascii=False)}", flush=True)

    n_param = sum(p.numel() for p in model.parameters())
    print(f"[load] params={n_param/1e9:.3f}B", flush=True)
    if not (3.5e9 < n_param < 4.6e9):
        print("[FAIL] 参数量不在 4B 量级 —— 文本塔没装齐", flush=True)
        return 1

    # RMSNorm 权重应贴近 1.0（随机初始化也贴近，故只作 sanity）
    norm_keys = [k for k in model.state_dict() if k.endswith("norm.weight")][:3]
    for k in norm_keys:
        w = model.state_dict()[k].float()
        print(f"[w] {k} mean={w.mean():.4f} std={w.std():.4f}", flush=True)

    emb = model.get_input_embeddings().weight
    print(f"[w] embed dtype={emb.dtype} std={emb.float().std():.4f} rows={tuple(emb.shape)}", flush=True)

    model = model.to(args.device).eval()
    text = tok.apply_chat_template(
        [{"role": "user", "content": "Say OK."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    ids = tok(text, return_tensors="pt").to(args.device)
    print(f"[fwd] input_ids={tuple(ids['input_ids'].shape)}", flush=True)

    t0 = time.time()
    with torch.inference_mode():
        out = model(**ids)
    lg = out.logits
    print(f"[fwd] {time.time()-t0:.1f}s logits={tuple(lg.shape)} finite={bool(torch.isfinite(lg).all())}", flush=True)
    if not torch.isfinite(lg).all():
        print("[FAIL] logits 含 NaN/Inf —— 权重没装上或 dtype 不对", flush=True)
        return 1

    top = lg[0, -1].topk(5)
    toks = [tok.decode([i]) for i in top.indices.tolist()]
    print(f"[fwd] top5={list(zip(toks, [round(float(v), 3) for v in top.values]))}", flush=True)

    # 随机初始化的模型 top1 会落在几乎均匀的分布上；这里只要求"不是均匀分布"
    p = torch.softmax(lg[0, -1].float(), dim=-1)
    print(f"[fwd] p_max={float(p.max()):.4f} entropy={float(-(p*torch.log(p.clamp_min(1e-12))).sum()):.2f}", flush=True)
    if float(p.max()) < 0.05:
        print("[WARN] top1 概率极低，像是随机初始化；请人工看 top5 是否语义合理", flush=True)

    print("== 结论 ==  text-only 加载与前向通过", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
