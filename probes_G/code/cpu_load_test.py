"""在 CPU 上验证 load_text_only 的完整加载与前向（不需要 GPU）。

用于在 GPU 队列排到之前提前发现加载逻辑问题：
  - 426 个文本张量能否全部装入
  - 缺失键是否只有 tied 的 lm_head.weight
  - tie_weights 之后 lm_head 是否指向 embed_tokens
  - 前向能否跑通并输出有限值
"""
from __future__ import annotations

import sys
import time

import torch

D = "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text"
sys.path.insert(0, "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/DSAA2012/probes_G/code")
sys.path.insert(0, "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/code")

from backends import load_text_only  # noqa: E402

torch.set_num_threads(4)

t0 = time.time()
model, stats = load_text_only(D, torch)
print("load_s", round(time.time() - t0, 1), flush=True)
print("stats", stats, flush=True)

shared = model.lm_head.weight is model.model.embed_tokens.weight
print("lm_head shares storage with embed_tokens:", shared, flush=True)

model.eval()
ids = torch.tensor([[151643, 9707, 11, 1879, 30]])  # 任意短序列，只为验证前向
t1 = time.time()
with torch.inference_mode():
    out = model(input_ids=ids)
dt = time.time() - t1
logits = out.logits.float()
print("logits", tuple(logits.shape), "forward_s", round(dt, 2), flush=True)
print("finite:", bool(torch.isfinite(logits).all()), "| absmax", float(logits.abs().max()), flush=True)
print("CPU_FORWARD_OK" if torch.isfinite(logits).all() else "CPU_FORWARD_NAN")
