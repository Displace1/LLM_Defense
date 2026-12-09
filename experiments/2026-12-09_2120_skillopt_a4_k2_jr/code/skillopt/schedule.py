"""文本学习率 L_t（§3.8 L5a / §5）。

L_t 计的是**编辑条数**，不是字数：产物只有 5 句，单看条数太粗，
所以真正的步长是 L_t × (content ≤ 45 词) 的乘积（§3.4 约束 5）。
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config


def steps_per_epoch(n_dtr: int, batch_size: int) -> int:
    """⌈|Dtr|/B⌉。2800/200 = 14。"""
    if batch_size <= 0:
        raise ValueError(f"batch_size 必须为正，收到 {batch_size}")
    return math.ceil(n_dtr / batch_size)


def cosine_frac(step: int, total_steps: int) -> float:
    """0.5·(1+cos(π·step/total))，供 text_lr 与日志复用。step/total 先夹到 [0,1]。"""
    if total_steps <= 0:
        return 1.0
    frac = min(1.0, max(0.0, step / total_steps))
    return 0.5 * (1.0 + math.cos(math.pi * frac))


def text_lr(step: int, total_steps: int, cfg: "Config") -> int:
    """L5a：cosine 衰减到 floor，返回整数条数。

    schedule="constant" 时恒为 l_init；否则 floor + (init-floor)·cosine_frac 四舍五入。
    末步必须落在 l_floor 上：cosine_frac(total)=0 保证 raw=floor，四舍五入不会抬上去。
    """
    if cfg.budget.schedule == "constant":
        return cfg.budget.l_init
    if cfg.budget.schedule != "cosine":
        raise ValueError(f"unknown L_t schedule: {cfg.budget.schedule!r}")
    lo, hi = cfg.budget.l_floor, cfg.budget.l_init
    raw = lo + (hi - lo) * cosine_frac(step, total_steps)
    return max(lo, min(hi, int(round(raw))))
