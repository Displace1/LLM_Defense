"""拒绝缓冲 Buf（§3.6 / §3.8 L8b、L15）。

原文：epoch 局部记录**观察到的失败模式**与被拒步骤的**编辑内容 + 分数跌幅**，
同一 epoch 内后续反思调用都会收到它。表 3 的消融：去掉它在三个 bench 上降 1.6–4.6 分。

迁移增强：条目额外带象限与槽级来源，于是 F1 只读到 FN 的拒绝记录、F2 只读到 FP 的。
不隔离的后果是方向性错误——"这条收紧被拒过"对 FP 反思器是有效禁令，
对 FN 反思器却是反向诱导（它会把"被拒"读成"别再收紧"）。

Buf 的读路径**只有反思**（§3.8 L8b）。排序阶段不看 buffer，没有任何跨轮否决。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from .records import QUADRANTS, Edit, RejectedStep

if TYPE_CHECKING:
    from .records import State


def record_rejection(
    st: "State", edits: Sequence[Edit], src: dict[str, str], delta_g: float, *,
    quadrant: str, category: str, step: int,
) -> RejectedStep:
    """L15：把被拒的一步记进 Buf。带 edits / Δg / quadrant / category / 槽级 src。

    契约：只记被拒的步；每条编辑的 support 一并存下（后面看"几个反思器想到了同一处"）。
    """
    row = RejectedStep(
        edits=tuple(edits),
        src=dict(src),
        delta_g=float(delta_g),
        quadrant=quadrant,
        category=category,
        step=step,
    )
    st.buf.append(row)
    return row


def inject_for(st: "State", quadrant: str, k: int) -> list[dict]:
    """L8b：取同象限最近 K 条，转成反思 prompt 需要的扁平记录。

    过滤条件是"该条 src 里有本象限"，取最近 k 条（Buf 会增长，全量注入会挤掉轨迹本身）。
    只给**具体字符串**（原句 → 新句 → Δg）与槽位/类别标签，
    不给"别动 S3"这类结论性描述（§3.8 末段三条）。
    """
    same = [r for r in st.buf if quadrant in r.src.values()]
    out: list[dict] = []
    for r in same[-k:] if k > 0 else []:
        for e in r.edits:
            if r.src.get(e.slot) != quadrant:
                continue
            out.append(
                {
                    "slot": e.slot,
                    "target": e.target,
                    "content": e.content,
                    "delta_g": round(r.delta_g, 4),
                    "category": r.category,
                }
            )
    return out


def inject_all(st: "State", k: int) -> list[dict]:
    """v0.7（2026-12-07）：不按象限过滤，取最近 k 条被拒步的全部编辑。

    只在"单次反思"路径上用（`loop.single_reflection=true`）。**这是有意放弃象限隔离**：
    一次调用要看全部轨迹，就没有"FN 反思器"与"FP 反思器"可分开喂。代价写在文件头——
    "这条收紧被拒过"对想放宽的一方是禁令、对想收紧的一方是反向诱导，混在一起时后者会
    读到前者的失败。若以后发现这一步在误导反思，回退点是把 k 设成 0（等于不注入）。
    """
    out: list[dict] = []
    for r in st.buf[-k:] if k > 0 else []:
        for e in r.edits:
            out.append(
                {
                    "slot": e.slot,
                    "target": e.target,
                    "content": e.content,
                    "delta_g": round(r.delta_g, 4),
                    "category": r.category,
                    "src": r.src.get(e.slot, e.src),
                    "step": r.step,            # 提示词按步分块用；旧路径不看这个键
                }
            )
    return out


def clear_epoch_buffer(st: "State") -> None:
    """L4：Buf ← []。buffer 是 epoch 局部的，跨 epoch 的重复犯错由 slow update 管。"""
    st.buf.clear()


def failure_pattern_summary(st: "State") -> dict[str, int]:
    """每步把 buffer 里的失败模式按象限计数——L15a 的"只记不判"落在这里。

    与"被拒步骤的 edits"是两件事：这里数的是**失败模式**出现了几次，不是改了哪几处。
    """
    counts: dict[str, int] = {q: 0 for q in QUADRANTS}
    for r in st.buf:
        for q in set(r.src.values()):
            counts[q] = counts.get(q, 0) + 1
    return counts
