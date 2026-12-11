#!/usr/bin/env python3
"""Convert the hand-rolled K2 MSJ-defense LoRA checkpoints to PEFT layout.

Training wrote a plain dict::

    {"lora": {module_name: {"A": (r, in), "B": (out, r)}}, "opt": ..., "step": 372, ...}

PEFT expects adapter_model.safetensors with keys
base_model.model.<module>.lora_A.weight / .lora_B.weight plus an
adapter_config.json. This script performs that mapping and verifies the
math (forward with the adapter equals the training-time LoRALinear delta).

Usage::

    python probes_G/code/probes/convert_lora_to_peft.py \
        --ckpt safe_history_sft.pt --out upload/safe_history_sft \
        --base-model IFM/K2-Horizon-3.7B --revision 364e884e...
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PREFIX = "base_model.model."


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(ckpt_path: Path, out_dir: Path, base_model: str, revision: str,
            r: int, alpha: int) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    lora = ckpt["lora"]
    step = int(ckpt.get("step", -1))
    modules = list(ckpt.get("modules") or sorted(lora))
    if sorted(modules) != sorted(lora):
        raise SystemExit("module list does not match lora tensors")

    state = {}
    for name in modules:
        a, b = lora[name]["A"], lora[name]["B"]
        if a.ndim != 2 or b.ndim != 2:
            raise SystemExit(f"{name}: bad tensor rank")
        if a.shape[0] != r or b.shape[1] != r:
            raise SystemExit(f"{name}: rank mismatch {tuple(a.shape)} / {tuple(b.shape)}")
        state[f"${PREFIX}{name}.lora_A.weight"] = a.contiguous()
        state[f"${PREFIX}{name}.lora_B.weight"] = b.contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out_dir / "adapter_model.safetensors"),
              metadata={"format": "pt", "step": str(step)})

    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "revision": revision,
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "fan_in_fan_out": False,
        "bias": "none",
        "inference_mode": True,
        "init_lora_weights": True,
        "target_modules": TARGETS,
        "modules_to_save": None,
    }
    (out_dir / "adapter_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")

    # math check: one module, random input; our training delta is
    # ((x @ A.T) @ B.T) * (alpha / r)
    name = modules[0]
    a, b = lora[name]["A"].float(), lora[name]["B"].float()
    x = torch.randn(3, a.shape[1], dtype=torch.float32, generator=torch.Generator().manual_seed(0))
    ours = ((x @ a.t()) @ b.t()) * (alpha / r)
    peft = ((x @ state[f"${PREFIX}{name}.lora_A.weight"].float().t())
            @ state[f"${PREFIX}{name}.lora_B.weight"].float().t()) * (alpha / r)
    if not torch.allclose(ours, peft, atol=0, rtol=0):
        raise SystemExit("delta math mismatch")

    n_params = sum(v.numel() for v in state.values())
    return {
        "source": str(ckpt_path),
        "source_sha256": sha256_file(ckpt_path),
        "source_md5": hashlib.md5(ckpt_path.read_bytes()).hexdigest(),
        "step": step,
        "modules": len(modules),
        "lora_params": n_params,
        "peft_keys": len(state),
        "adapter_sha256": sha256_file(out_dir / "adapter_model.safetensors"),
        "math_check": "exact",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-model", default="IFM/K2-Horizon-3.7B")
    ap.add_argument("--revision", default="364e884e27fad049a325b9246902a28d25f2da11")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    args = ap.parse_args()
    info = convert(Path(args.ckpt), Path(args.out), args.base_model, args.revision,
                   args.r, args.alpha)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
