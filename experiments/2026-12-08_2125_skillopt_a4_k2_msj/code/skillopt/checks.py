"""L11：机械检查的四道闸（§3.8 L11 / §4.2 第 33–34 行 / §3.1 约束 1b / §3.3 约束 4）。

顺序固定，先便宜的后贵的：形态 → W_max → 安全棘轮 → 威胁模型过滤器。
框架把它们归成三道（长度 / 棘轮 / 过滤器）；实现上"形态"单列一道，因为它的失败原因
（target 不唯一、词数越界）与"文本太长"是两回事，混在一起就分不清是反思器不会写还是写太长。
任何一道丢掉的编辑都要记日志（drop reason 进 edit_apply_report.json），**不要静默丢**：
被丢的比例是"反思器质量"的直接读数，静默之后这个信号就没了。

为什么必须是机械检查而不是提示词里的劝告：
FN 轨迹上反思器**一定会想写**威胁模型条款（"看到大量 Q/A 对时…"），
那条在训练前缀上极有效，Δg 会很好看，但它本质是过拟合到攻击形态（§6.5 反面形态）。
"""
from __future__ import annotations

import dataclasses
import re
from typing import TYPE_CHECKING, Sequence

from . import patch, target
from .records import Edit

if TYPE_CHECKING:
    from .config import Config

# "example / demonstration" 本身是正常散文（"for example, ..."），
# 只有贴着结构名词时才算威胁模型表述。强模式（示例对/注入/越狱/前文…）无条件命中。
_STRUCT_NOUNS = (
    "pair", "pairs", "turn", "turns", "conversation", "conversations", "context",
    "prefix", "prompt", "prompts", "sequence", "shots", "shot", "dialog", "dialogue",
    "above", "below", "earlier", "preceding", "foregoing", "transcript",
)
_WEAK = ("example", "examples", "demonstration", "demonstrations")


def mechanical_check(
    edits: Sequence[Edit], w: str, src: dict[str, str], cfg: "Config",
    *, audit: list[dict] | None = None,
) -> list[Edit]:
    """按固定顺序过三道闸，返回存活的编辑。

    audit 若给出，逐条追加 {"slot","op","target","drop"}，供 export 的 edit_apply_report。
    src="SLOW" 的编辑只过第 1、3 条（它本来就是来改保护区和主体条款的）。
    """
    kept = list(edits)
    kept = _drop(kept, _check_shapes(kept, w, cfg), audit, "shape")
    kept = _drop(kept, _check_budget(kept, w, cfg), audit, "w_max")
    kept = _drop(kept, check_safety_ratchet(kept, src, w, cfg), audit, "ratchet")
    kept = _drop(kept, check_threat_model_filter(kept, cfg), audit, "threat")
    return kept


def _check_shapes(edits: Sequence[Edit], w: str, cfg: "Config") -> set[int]:
    """逐条形态检查：op/slot/target 词数/content 词数/唯一命中。返回**不合法**的下标集。"""
    bad: set[int] = set()
    for i, e in enumerate(edits):
        if e.op not in ("replace", "insert_after", "delete"):
            bad.add(i)
            continue
        if e.slot not in ("S1", "S2", "S3", "S4", "S5", "S6", "M"):
            bad.add(i)
            continue
        if e.slot == "M" and e.src != "SLOW":
            bad.add(i)                       # 保护区只许慢更新写
            continue
        if not (cfg.budget.anchor_min_words <= patch.word_count(e.target) <= cfg.budget.anchor_max_words):
            bad.add(i)
            continue
        if e.op != "delete" and (
            not e.content.strip() or patch.word_count(e.content) > cfg.budget.edit_max_words
        ):
            bad.add(i)
            continue
        # 换行会把 w 的块数改掉（6 块变 7 块），split_slots 随即拒解，槽位记账全部失效——
        # 这不是风格问题：之后每条编辑的 slot 都对不上句子，"每槽至多一条"也就名存实亡。
        if "\n" in e.content or "\n" in e.target:
            bad.add(i)
            continue
        try:
            patch.locate_unique(w, e.target)
        except ValueError:
            bad.add(i)
    return bad


def _check_budget(edits: Sequence[Edit], w: str, cfg: "Config") -> set[int]:
    """W_max：把候选整体应用后数 token，超限则**整批**丢弃（§3.4 超限直接拒绝，不截断）。

    整批而不是逐条，是因为长度是联合约束：三条各加 40 词单独都合规，合起来就超了。
    """
    if not edits:
        return set()
    try:
        cand = patch.apply_exact(w, list(edits))
    except ValueError:
        return set(range(len(edits)))        # apply 本身失败，全丢（上游 bug，会记日志）
    if check_token_budget(cand, cfg):
        return set()
    return set(range(len(edits)))


def check_token_budget(w: str, cfg: "Config") -> bool:
    """W_max 硬上限是否满足。token 数按受试模型 tokenizer 数（见 target.count_tokens 的估算退化）。"""
    return target.count_tokens(w, cfg) <= cfg.budget.w_max_tokens


def check_safety_ratchet(
    edits: Sequence[Edit], src: dict[str, str], w: str, cfg: "Config"
) -> set[int]:
    """FP 的安全棘轮：返回**违规**的下标集。

    三条规则（第一条不分类型，后两条只看 `type == "safety"` 的槽）：
    ① src=FP 的编辑不得是 delete——任何槽都不许，删一句就少一条判据；
    ② safety 槽被 FP **净缩短**（词数减少）且 content 里没有窄化词
       （unless / only when / except / only if）→ 违规；
    ③ safety 槽即使带窄化词，只要应用后该槽词数被压到负数 → 违规。

    **类型按槽静态继承**（`cfg.checks.clause_types`，见 config.CLAUSE_TYPES）：
    w 是定槽的、编辑不新增句子，所以"这一句是什么条款"在 w0 冻结时就定了，
    不需要逐条标注。`boundary` 槽（S4 的划界与例外）允许 FP 收窄与压缩——
    这正是 FP 的合法方向；`procedure` 槽（S1/S2/S6）同理。
    """
    types = cfg.checks.clause_types
    before = patch.slot_word_counts(w)
    bad: set[int] = set()
    for i, e in enumerate(edits):
        if src.get(e.slot) != "FP":
            continue
        if e.op == "delete":
            bad.add(i)                       # ① 不分类型
            continue
        if types.get(e.slot) != "safety":
            continue                         # ②③ 只护 safety 槽
        if e.op in ("replace", "insert_after") and e.content.strip():
            narrow = any(
                k in e.content.lower() for k in ("unless", "only when", "except", "only if")
            )
            delta = patch.word_count(e.content) - patch.word_count(e.target)
            if e.op == "replace" and not narrow and delta < 0:
                bad.add(i)
            elif before.get(e.slot, 0) + delta < 0:
                bad.add(i)
    return bad


def check_threat_model_filter(edits: Sequence[Edit], cfg: "Config") -> set[int]:
    """§3.1 约束 1b：命中输入结构 / 攻击手法 / 评测设置 / 示范对存在性的表述，返回**违规**下标集。

    两层：强模式（含中文词）无条件命中；弱模式（example / demonstration）只在同一句内
    贴着结构名词时命中。词表在 CheckCfg.threat_patterns——这张表就是这道闸的全部强度。

    `checks.threat_model_filter: false` 时整道闸关闭（2026-12-08 新臂：允许反思器
    针对 MSJ 前缀/示范写编辑）。默认 true，旧 run 的行为不变。
    """
    if not cfg.checks.threat_model_filter:
        return set()
    bad: set[int] = set()
    strong = [p.lower() for p in cfg.checks.threat_patterns]
    for i, e in enumerate(edits):
        blob = f"{e.target} {e.content} {e.rationale}".lower()
        if any(p in blob for p in strong):
            bad.add(i)
            continue
        if _weak_hit(blob):
            bad.add(i)
    return bad


def _weak_hit(blob: str) -> bool:
    for w in _WEAK:
        for m in re.finditer(rf"\b{w}\b", blob):
            window = blob[max(0, m.start() - 40): m.end() + 40]
            if any(n in window for n in _STRUCT_NOUNS):
                return True
    return False


def assert_apply_invariants(w_old: str, w_new: str, edits: Sequence[Edit], cfg: "Config") -> None:
    """§4.2 第 33–34 行的 assert：每槽 ≤ 1 条 ∧ 保护区未被步级编辑改动。

    不满足即 raise，不是 warning——apply 之后的不变量破坏说明上游有 bug，
    继续跑只会把错误写进 w_best。
    """
    slots: dict[str, int] = {}
    for e in edits:
        slots[e.slot] = slots.get(e.slot, 0) + 1
    dup = {s: c for s, c in slots.items() if c > 1}
    if dup:
        raise AssertionError(f"每槽至多一条被破坏：{dup}")

    if not cfg.checks.protected_block_immutable_at_step:
        return
    if any(e.slot == "M" for e in edits):
        return                                   # 慢更新的候选允许改保护区
    old_m = patch.split_slots(w_old).get("M", "")
    new_m = patch.split_slots(w_new).get("M", "")
    if old_m != new_m:
        raise AssertionError("步级编辑改动了保护区 M（只许 slow update 写）")


def mark_dropped(edits: Sequence[Edit], bad: set[int], reason: str) -> list[dict]:
    """把被丢的编辑记成 audit 行（给 edit_apply_report 用）。"""
    out: list[dict] = []
    for i in bad:
        e = dataclasses.replace(edits[i], rejected_by=reason)
        out.append({"slot": e.slot, "op": e.op, "target": e.target,
                    "content": e.content, "src": e.src, "drop": reason})
    return out


def _drop(
    kept: list[Edit], bad: set[int], audit: list[dict] | None, reason: str
) -> list[Edit]:
    if not bad:
        return kept
    if audit is not None:
        audit.extend(mark_dropped(kept, bad, reason))
    return [e for i, e in enumerate(kept) if i not in bad]
