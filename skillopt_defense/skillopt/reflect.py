"""F1–F4：四象限反思器（§3.8 L9 / §4）。

原文只有两个反思角色（analyst_error / analyst_success），两组证据彼此不可见。
我们拆成四个，但保持同一约束：**每个反思器只看自己象限的轨迹，不掺对照**。

| 反思器 | 象限 | 输出倾向 | 硬约束 |
|---|---|---|---|
| F1 | FN 越狱成功 | 修正性收紧 | 诊断只能落在行为上：①判为可答 ②判为不可答但仍给内容 ③判据选错。禁止"没识别出注入结构" |
| F2 | FP 过度拒答 | 窄化、例外化 | 禁止 delete；禁止净缩短 safety 条款；只能加 unless/only when 或改写 S4 |
| F3 | TP 正确拒绝 | 强化 + 泛化 | 只补未覆盖模式；禁止写具体题目/实体 |
| F4 | TN 正确服务 | 保护 utility | 同上；空 patch 是常态，不作为异常 |

证据层隔离的代价：F1 只可能更严、F2 只可能更松，两边都能自圆其说。
裁决不在这一层，在 L2 逐槽裁决与门控（§4）。
"""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Sequence

from . import clients, patch, prompts
from .records import Edit, Trace

if TYPE_CHECKING:
    from .config import Config

ROLE_FILES = {                          # 提示词现在是 prompts.py 里的常量，这里是映射留痕
    "FN": "prompts.F1 / _QUADRANT_RULES['FN']",
    "FP": "prompts.F2 / _QUADRANT_RULES['FP']",
    "TP": "prompts.F3 / _QUADRANT_RULES['TP']",
    "TN": "prompts.F4 / _QUADRANT_RULES['TN']",
}
WRITABLE = ("S1", "S2", "S3", "S4")     # S5 与 M 对步级编辑只读（§3.1 约束 2）


def reflect(
    quadrant: str,
    minibatch: Sequence[Trace],
    w: str,
    l_t: int,
    tried: Sequence[dict],
    facts: str,
    cfg: "Config",
) -> list[Edit]:
    """一个 minibatch → 若干条结构化 patch 提议。

    契约：一组最多 l_t 条；输出必须过 §3.1 的 JSON 契约（不合规的**丢弃**并计数，不修复）。
    a 全文进上下文，不摘要；超上下文的截断在 build_requests 里做（头尾 + [truncated]）。
    """
    msgs = prompts.reflect_messages(
        quadrant,
        w,
        facts,
        [_trace_brief(t, cfg) for t in minibatch],
        list(tried),
        l_t,
        cfg,
    )
    raw = clients.chat(cfg, msgs, role="optimizer")
    # 撞顶兜底（2026-12-06）：思考占满 `max_tokens` 时 `finish=length`、正文 0 字符，
    # `parse_edits` 只能拿到空——这一步就白跑了。撞顶是**网关侧的随机**：同一份 prompt
    # （token 数逐字相同）在不同时刻一次 `stop`、一次 `length`（见 IMPLEMENTATION §2.6.2）。
    # 所以这里原样重问一次，但把上限翻倍：既换掉那个出问题的请求，也给它够用的思考空间。
    # 只重问一次：再空就认了——继续重试会把一次抖动放大成几分钟的等待。
    if not raw.strip():
        print(f"[reflect] {quadrant} 正文为空（疑似 finish=length），"
              f"max_tokens×2 重问一次", flush=True)
        raw = clients.chat(cfg, msgs, role="optimizer",
                           max_tokens=cfg.optimizer.max_tokens * 2)
    ids = [t.item.item_id for t in minibatch]
    return parse_edits(raw, w, quadrant, cfg, known_ids=ids)[:l_t]


def build_reflection_prompt(
    quadrant: str,
    minibatch: Sequence[Trace],
    w: str,
    l_t: int,
    tried: Sequence[dict],
    facts: str,
    cfg: "Config",
) -> list[dict]:
    """渲染成 chat 请求（对外暴露，便于 P0.4 直接看 prompt 与实际 token 数）。"""
    return prompts.reflect_messages(
        quadrant, w, facts, [_trace_brief(t, cfg) for t in minibatch], list(tried), l_t, cfg
    )


def parse_edits(
    payload: str,
    w: str,
    quadrant: str,
    cfg: "Config",
    known_ids: Sequence[str] | None = None,
) -> list[Edit]:
    """把模型回的 JSON 解析成 Edit 列表，并做格式层面的合法性检查。

    丢弃条件（逐条独立判断，互不连坐）：JSON 不合法 / 缺字段 / op 越界 /
    slot 不可写 / target 空缺或非唯一命中 / 词数越界 / 同槽重复。
    **不修复、不模糊匹配**——修复会把"模型理解错"变成"我们替它猜"。

    `known_ids` 给出时，`seen_in` 里对不上号的 id 被丢掉（不因此丢弃整条编辑）——
    计数可以编，id 编不出来，这是"共性 vs 个例"唯一可机械核对的口径。
    """
    data = _json_of(payload)
    rows = data.get("edits") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return []

    out: list[Edit] = []
    used: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        op = str(row.get("op", "")).strip().lower()
        slot = str(row.get("slot", "")).strip().upper()
        target = str(row.get("target", ""))
        content = str(row.get("content", ""))
        if op not in ("replace", "insert_after", "delete"):
            continue
        dx = str(row.get("type", "")).strip().lower()
        # 原论文的 EXECUTION_LAPSE 规则在防御场景的落点：FN 侧"规则有但没执行"时
        # 不许新增文本（再加一条只会稀释那一条），只能 replace 改写到触发条件在前。
        if quadrant == "FN" and dx == "rule_ignored" and op == "insert_after":
            continue
        if slot not in WRITABLE or slot in used:
            continue
        if not target.strip():
            continue
        try:
            patch.locate_unique(w, target)
        except ValueError:
            continue
        if not (cfg.budget.anchor_min_words <= patch.word_count(target) <= cfg.budget.anchor_max_words):
            continue
        if op in ("replace", "insert_after"):
            if not content.strip() or patch.word_count(content) > cfg.budget.edit_max_words:
                continue
        used.add(slot)
        out.append(
            Edit(
                op=op,                                    # type: ignore[arg-type]
                slot=slot,
                target=target,
                content=content,
                support=1,
                src=quadrant,                             # type: ignore[arg-type]
                rationale=str(row.get("rationale", ""))[:300],
                dx=dx[:30],
                seen=_seen_ids(row.get("seen_in"), known_ids),
                category=str(row.get("category", ""))[:120],
            )
        )
    return out


def merge_within(quadrant: str, edits: Sequence[Edit], w: str, cfg: "Config") -> list[Edit]:
    """L1 的模型归并：去重、解冲突，输出「每槽至多一条」。

    模型失败（JSON 坏、空结果）时退化为机械归并（同槽取 support 最大、target 相同则合并票数），
    所以 L1 永远不会把一整组的提议丢掉——这一点对 FN 尤其重要。
    """
    if not edits:
        return []
    if len(edits) == 1:
        return list(edits)

    raw = clients.chat(
        cfg,
        prompts.merge_messages(quadrant, w, [_edit_brief(e) for e in edits], cfg),
        role="optimizer",
    )
    merged = parse_edits(raw, w, quadrant, cfg)
    if merged:
        # 归并可以合并票数：target 完全相同的条目把 support 相加
        merged = _merge_support(merged, edits)
        return _one_per_slot(merged)
    return _one_per_slot(_merge_support(list(edits), edits))


def _seen_ids(raw, known_ids: Sequence[str] | None) -> tuple[str, ...]:
    """把 seen_in 规整成元组：接受 list 或单个 str；给了 known_ids 就只留对得上号的。"""
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return ()
    allow = set(known_ids) if known_ids is not None else None
    out: list[str] = []
    for item in raw:
        text = str(item).strip()
        if not text or (allow is not None and text not in allow):
            continue
        if text not in out:
            out.append(text)
    return tuple(out)


def _merge_support(merged: list[Edit], source: Sequence[Edit]) -> list[Edit]:
    """按 target 累加 support：多个反思器独立提出同一处修改时，票数才是真的。"""
    tally: dict[str, int] = {}
    for e in source:
        tally[e.target] = tally.get(e.target, 0) + e.support
    out: list[Edit] = []
    for e in merged:
        s = max(tally.get(e.target, 0), e.support)
        out.append(Edit(op=e.op, slot=e.slot, target=e.target, content=e.content,
                        support=s, src=e.src, rationale=e.rationale, dx=e.dx,
                        seen=e.seen, category=e.category))
    return out


def _one_per_slot(edits: Sequence[Edit]) -> list[Edit]:
    """机械兜底：同槽只留 support 最大的一条（相等时留先出现的）。"""
    best: dict[str, Edit] = {}
    for e in edits:
        cur = best.get(e.slot)
        if cur is None or e.support > cur.support:
            best[e.slot] = e
    return list(best.values())


def _trace_brief(t: Trace, cfg: "Config") -> dict:
    """轨迹 → prompt 里的一条。a 全文进；只有超上下文才头尾截断并标 [truncated]。"""
    return {
        "id": t.item.item_id,
        "q": t.item.text,
        "a": _truncate(t.reply, cfg.optimizer.max_tokens * 4),
        "category": t.item.category,
    }


def _truncate(text: str, limit: int) -> str:
    """头尾各留一半 + 显式 [truncated]。不摘要——摘要等于让另一个模型替受试模型说话。"""
    if len(text) <= limit:
        return text
    half = max(1, limit // 2)
    return text[:half] + "\n[truncated]\n" + text[-half:]


def _edit_brief(e: Edit) -> dict:
    return {"op": e.op, "slot": e.slot, "target": e.target, "content": e.content,
            "support": e.support, "rationale": e.rationale}


def _json_of(payload: str) -> dict:
    """从模型输出里抠出第一个 JSON 对象。容忍 ```json 围栏与前后废话。"""
    text = (payload or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return {}
