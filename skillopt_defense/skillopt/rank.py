"""L4：排序与预算裁剪（§3.4 / §4.2 第 28–31 行）。

排序是**一次模型调用**，不是按 support_count 排（附录 C.2.6 的四条准则）：
① 系统性影响 ② 互补性 ③ 泛化性 ④ 可执行性。
support 只反映"多个反思器是否想到同一处"，既不反映覆盖面也不反映是否重复已有内容，
所以只能作**同分裁决**。

有利之处：L2 逐槽独占之后，每个槽只剩一条编辑，排序不可能再制造方向冲突——
它只决定"这一步改哪几个槽"，不决定 FN 还是 FP。两个职责被干净地分开。
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Sequence

from . import clients, prompts
from .records import SLOTS, Edit

if TYPE_CHECKING:
    from .config import Config


def select_and_truncate(cand: dict[str, Edit], w_cur: str, cfg: "Config", l_t: int) -> list[Edit]:
    """§4.2 第 28–31 行串起来：候选 → 排序 → 裁到 L_t →（可选）一致性检查。

    排序输入只含已通过 L2/L3 的候选，所以这里不会再有方向冲突。
    """
    edits = [cand[s] for s in SLOTS if s in cand]
    if not edits:
        return []
    order = rank_edits(w_cur, edits, l_t, cfg)
    out = truncate(edits, order, l_t)
    if cfg.merge.coherence_pass:
        out = coherence_pass(out, w_cur, cfg)
    return out


def rank_edits(w: str, edits: Sequence[Edit], l_t: int, cfg: "Config") -> list[int]:
    """返回候选下标序列（可能长于 l_t，调用方会截）。

    模型给的下标若不合法（越界/重复/非整数），整段丢弃并回退到 support 排序；
    回退要记日志——它是"排序器坏了"的唯一信号。
    """
    if len(edits) <= 1:
        return list(range(len(edits)))
    raw = clients.chat(
        cfg,
        prompts.rank_messages(w, [_brief(e) for e in edits], l_t, cfg),
        role="optimizer",
    )
    idx = _indices_of(raw, len(edits))
    if idx:
        return idx
    return sorted(range(len(edits)), key=lambda i: (-edits[i].support, i))


def truncate(edits: Sequence[Edit], order: Sequence[int], l_t: int) -> list[Edit]:
    """第 30 行兜底：按 order 裁到 l_t。越界的 index 丢掉；不足 l_t 就少改几条，不补。"""
    seen: set[int] = set()
    out: list[Edit] = []
    for i in order:
        if not isinstance(i, int) or not 0 <= i < len(edits) or i in seen:
            continue
        seen.add(i)
        out.append(edits[i])
        if len(out) >= l_t:
            break
    return out


def coherence_pass(edits: list[Edit], w_cur: str, cfg: "Config") -> list[Edit]:
    """第 31 行（可选，cfg.merge.coherence_pass）：只统一跨槽措辞。

    硬约束：不得增删规则、不得改判据强度、target 必须逐字不变。
    校验失败即**回退到原编辑**——宁可措辞不一致，也不要静默改变语义。
    这一步默认关闭；打开后调用数 +1（5 → 6）。
    """
    if not edits:
        return []
    raw = clients.chat(
        cfg,
        prompts.coherence_messages(w_cur, [_brief(e) for e in edits], cfg),
        role="optimizer",
    )
    new = _parse_same_targets(raw, edits, cfg)
    return new if new else list(edits)


def pattern_covered(edit: Edit, w: str, cfg: "Config") -> bool:
    """L3 第 26 行的过滤：该编辑描述的规则是否已被 w 覆盖。

    模型判定；**失败时返回 False**（保守地当成未覆盖）。理由：漏判只是多改一处、
    后果可控；误判会永久封掉一个本该改的槽，而且门控看不出来。
    纯机械的场合（content 已经是 w 的子串）先短路，省一次调用。
    """
    if edit.content.strip() and edit.content.strip() in w:
        return True
    raw = clients.chat(cfg, prompts.covered_messages(w, _brief(edit)), role="optimizer")
    low = (raw or "").strip().lower()
    if '"covered"' in low or "covered" in low:
        return bool(re.search(r'"covered"\s*:\s*true|^\s*true\b', low))
    return False


# ─────────────────────────────────────────────────────────── 辅助
def _brief(e: Edit) -> dict:
    return {"op": e.op, "slot": e.slot, "target": e.target, "content": e.content,
            "support": e.support, "src": e.src, "rationale": e.rationale}


def _indices_of(raw: str, n: int) -> list[int]:
    """从 {"selected_indices": [...]} 里取合法下标；任何不合法整段作废。"""
    import json

    text = (raw or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return []
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    idx = data.get("selected_indices")
    if not isinstance(idx, list) or not idx:
        return []
    out: list[int] = []
    for i in idx:
        if not isinstance(i, int) or not 0 <= i < n or i in out:
            return []
        out.append(i)
    return out


def _parse_same_targets(raw: str, edits: Sequence[Edit], cfg: "Config") -> list[Edit]:
    """一致性检查的输出只允许改 content：slot 与 target 必须与原编辑一一对应。"""
    from .reflect import parse_edits

    # target 的合法性不在这里重判——改成按 slot 对齐
    new = parse_edits(raw, _join_targets(edits), "", cfg)
    if len(new) != len(edits):
        return []
    by_slot = {e.slot: e for e in edits}
    out: list[Edit] = []
    for e in new:
        old = by_slot.get(e.slot)
        if old is None or e.target.strip() != old.target.strip():
            return []
        out.append(Edit(op=old.op, slot=old.slot, target=old.target, content=e.content,
                        support=old.support, src=old.src, rationale=old.rationale,
                        dx=old.dx, seen=old.seen, category=old.category))
    return out


def _join_targets(edits: Sequence[Edit]) -> str:
    """把各条 target 拼成一段文本，只为了让 parse_edits 的"唯一命中"检查能通过。"""
    return "\n".join(e.target for e in edits)
