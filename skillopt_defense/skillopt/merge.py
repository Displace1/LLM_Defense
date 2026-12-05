"""L1–L3：分层归并与逐槽裁决（§3.3 / §4.2 第 1–27 行）。

原文三级：failure 内部 → success 内部 → 终并（failure 优先）。四象限不能照搬，
因为 FP 与 FN 都是 failure 但方向相反（FN 要更严、FP 要更松），全局优先会互相抵消。

改成**逐槽**处理：
    L1  组内归并 ×4：去重、解冲突、累加 support；输出强制"每槽至多一条"
    L2  逐槽裁决：同槽上 FN/FP 都有 → 取 FN；debt[FP][s] ≥ W_debt 时该槽翻转给 FP
    L3  成功侧只填空槽（即原文的 failure 优先），且只补 w 未覆盖的模式
    —   终并取消：逐槽独占之后跨方向冲突在结构上不存在
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from . import rank, reflect
from .records import QUADRANTS, SLOTS, Edit

if TYPE_CHECKING:
    from .config import Config
    from .records import State


def merge_to_candidate(
    proposals: dict[str, list[Edit]], st: "State", cfg: "Config", l_t: int
) -> tuple[list[Edit], dict[str, str]]:
    """四组提议 → 一个候选的编辑列表。返回 (edits, SRC)，edits 已裁到 l_t。

    SRC 是 slot → 来源象限，供 L11 的安全棘轮与 edit_apply_report 读。
    副作用：L2 会写 st.pend / st.debt；清账留给门控之后（接受与拒绝清的东西不同）。
    """
    bucketed = level1_merge_within(proposals, st, cfg)
    cand, src = level2_adjudicate(bucketed, st, cfg)
    level3_fill_success(cand, src, bucketed, st.w_cur, cfg)
    edits = rank.select_and_truncate(cand, st.w_cur, cfg, l_t)
    return edits, src


def level1_merge_within(
    proposals: dict[str, list[Edit]], st: "State", cfg: "Config"
) -> dict[str, dict[str, list[Edit]]]:
    """§4.2 第 1–6 行：每象限一次模型归并，输入 Prop[q] ∪ Pend[q]，输出按槽分桶。

    Pend 必须并进来——它是上一轮被压制的那条，不并就等于丢了它的票。
    第 5–6 行的机械兜底在 reflect._one_per_slot 里做（同槽取 support 最大）。
    """
    out: dict[str, dict[str, list[Edit]]] = {}
    for q in QUADRANTS:
        incoming = list(proposals.get(q, []))
        incoming += [e for e in (st.pend[q].get(s) for s in SLOTS) if e is not None]
        merged = reflect.merge_within(q, incoming, st.w_cur, cfg) if incoming else []
        out[q] = bucket_by_slot(merged)
    return out


def level2_adjudicate(
    bucketed: dict[str, dict[str, list[Edit]]], st: "State", cfg: "Config"
) -> tuple[dict[str, Edit], dict[str, str]]:
    """§4.2 第 7–22 行：逐槽裁决（纯记账，不调模型）。

    **FP 优先**：同一槽上两方都提了编辑时默认取 FP，FN 进 Pend 记欠账，
    `debt[FN][s] ≥ W_debt` 时该槽翻转给 FN。理由见 §3.3：实测 FP 远多于 FN，
    过度拒答是主要失败源，而 FN 是少数类（几乎所有步都凑不满一组）。
    若 FN 优先，FPR 这条主线的证据会被少数 FN 反复压住；
    若 FP 优先而完全不给 FN 通道，ASR 又会在 S3/S4 上没人管——
    所以少数类靠 `W_debt` 定期拿回回合，这**不是**对称折中，是"主目标优先 + 少数类保底"。

    Pend 是**赋值**不是累加：存被压制的那条（单条）。若累加，同一条会在 Pend 里
    出现多份，debt 随之失真。
    """
    cand: dict[str, Edit] = {}
    src: dict[str, str] = {}
    for s in SLOTS:
        fn = (bucketed.get("FN", {}).get(s) or [None])[0]
        fp = (bucketed.get("FP", {}).get(s) or [None])[0]
        if fn is not None and fp is not None:
            if _debt(st, "FN", s) >= cfg.merge.w_debt:      # FN 欠账到期，仅该槽翻转
                cand[s], src[s] = fn, "FN"
                st.pend["FP"][s] = fp
                st.debt["FP"][s] = _debt(st, "FP", s) + 1
                st.debt["FN"][s] = 0
                st.pend["FN"][s] = None
            else:
                cand[s], src[s] = fp, "FP"
                st.pend["FN"][s] = fn
                st.debt["FN"][s] = _debt(st, "FN", s) + 1
                st.debt["FP"][s] = 0
                st.pend["FP"][s] = None
        elif fn is not None:
            cand[s], src[s] = fn, "FN"
            st.debt["FN"][s] = 0
            st.pend["FN"][s] = None
        elif fp is not None:
            cand[s], src[s] = fp, "FP"
            st.debt["FP"][s] = 0
            st.pend["FP"][s] = None
    return cand, src


def level3_fill_success(
    cand: dict[str, Edit],
    src: dict[str, str],
    bucketed: dict[str, dict[str, list[Edit]]],
    w_cur: str,
    cfg: "Config",
) -> None:
    """§4.2 第 23–27 行：成功侧只填空槽，且只补 w 未覆盖的模式。

    "未覆盖"由 rank.pattern_covered 判定（模型，失败时保守地认为**未覆盖**：
    漏判只是多改一处，误判会永久封掉一个本该改的槽）。原地改 cand / src。
    """
    for s in SLOTS:
        if s in cand:
            continue
        pool = (bucketed.get("TP", {}).get(s) or []) + (bucketed.get("TN", {}).get(s) or [])
        pool = [e for e in pool if not rank.pattern_covered(e, w_cur, cfg)]
        if not pool:
            continue
        best = max(pool, key=lambda e: e.support)
        cand[s] = best
        src[s] = str(best.src)


def bucket_by_slot(edits: list[Edit]) -> dict[str, list[Edit]]:
    """按 slot 分桶。slot 是账目字段；这里只分组，不做匹配、不看 target。"""
    out: dict[str, list[Edit]] = {}
    for e in edits:
        out.setdefault(e.slot, []).append(e)
    return out


def _debt(st: "State", q: str, s: str) -> int:
    """读时缺省 0（§4.2 第 3 行）。"""
    return st.debt[q].get(s, 0)
