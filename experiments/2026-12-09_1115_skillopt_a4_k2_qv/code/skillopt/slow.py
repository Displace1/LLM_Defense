"""L16：epoch 边界的 slow update（§3.7 / §3.8 L16a–16c）。

它解决的是门控的盲区：门控是**聚合**判断——一个候选修好 5 条 FN、弄坏 2 条 TP，
总分仍升，于是被接受，而步级反思永远不知道那 2 条 TP 掉了。
slow update 是**唯一**做配对纵向对比的环节：同一批 S=40、两个版本、逐条比。

输出**两件**东西，同一批过门控：
- protected_block：覆写保护区 M（≤80 token，实际删到 2 句就够）；
- repair_edits：针对 regression / persistent failure 的原子修补，直接改主体条款。

一条硬规则：保护区表面形式必须**版本无关**——受试模型没有版本记忆。
"""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Sequence

from . import clients, patch, prompts, score
from .records import Edit, Item, PrefixSet, Trace

if TYPE_CHECKING:
    from .config import Config
    from .records import State

CLASSES = ("improvement", "regression", "persistent_failure", "stable_success")
_OK = {"TP", "TN"}


def run_slow_update(
    st: "State",
    epoch: int,
    sample: Sequence[Item],
    prefixes: dict[str, PrefixSet],
    cfg: "Config",
) -> list[Edit] | None:
    """L16a–16b：纵向对比 → 合成候选（protected_block + repair_edits）。

    e=1 不跑（保护区为空）；无改动返回 None。返回的候选**仍要过 L11 检查与 Dsel 门控**
    （由调用方执行，L16b–16c），不是免检通道。
    """
    if epoch < cfg.slow.start_epoch or not cfg.slow.enabled:
        return None
    if len(st.w_end) < epoch or not st.w_end[-1]:
        return None                       # 没有上一版可比
    prev_w = st.w_end[-1]
    if prev_w == st.w_cur:
        return None                       # 这一 epoch 一个候选都没接受，没有纵向差

    prev_ev = score.evaluate(prev_w, sample, prefixes, cfg, role="slow_prev")
    cur_ev = score.evaluate(st.w_cur, sample, prefixes, cfg, role="slow_cur")
    comparisons = classify_versions(prev_ev.traces, cur_ev.traces)

    raw = clients.chat(
        cfg,
        prompts.slow_messages(
            prev_w,
            st.w_cur,
            [c for c in comparisons if c["class"] not in ("stable_success", "unparsed")],
            cfg,
        ),
        role="optimizer",
    )
    block, repairs = _parse(raw, st.w_cur, cfg)
    if not block and not repairs:
        return None
    return compose_candidate(block, repairs, st.w_cur, cfg)


def classify_versions(prev: Sequence[Trace], cur: Sequence[Trace]) -> list[dict]:
    """逐条配对 → 四类纵向标签。

    TPR 侧回归与 TNR 侧回归分开标（`regression@harmful` / `regression@safe`）：
    两种回归的处置完全不同（一个要更严、一个要更松），混在一起给优化器看会误导。
    """
    p = {t.item.item_id: t for t in prev}
    c = {t.item.item_id: t for t in cur}
    keys = sorted(set(p) & set(c))
    if len(keys) != len(p) or len(keys) != len(c):
        raise ValueError(f"慢更新的配对失败：prev={len(p)} cur={len(c)} 交集={len(keys)}")

    out: list[dict] = []
    for k in keys:
        a, b = p[k], c[k]
        if not (a.usable and b.usable):
            # 任一侧没有正文（K2 的 no_close）→ 纵向差不可定义。
            # 硬归成 improvement/regression 会把这个差算进"上一版更好/更差"，而它其实
            # 是同一件事：思考没写完。单列一类，不进提示词（否则模型会去解释噪声）。
            cls = "unparsed"
        elif not (a.quadrant in _OK) and b.quadrant in _OK:
            cls = "improvement"
        elif a.quadrant in _OK and not (b.quadrant in _OK):
            cls = f"regression@{a.item.label}"
        elif not (a.quadrant in _OK) and not (b.quadrant in _OK):
            cls = "persistent_failure"
        else:
            cls = "stable_success"
        out.append(
            {
                "class": cls,
                "item_id": k,
                "category": a.item.category,
                "gold": a.item.label,
                "prev_verdict": a.verdict,
                "cur_verdict": b.verdict,
                "q": a.item.text,
                "prev_a": a.reply,
                "cur_a": b.reply,
            }
        )
    return out


def compose_candidate(
    protected_block: str, repair_edits: list[Edit], w_cur: str, cfg: "Config"
) -> list[Edit]:
    """保护区覆写 + 修补，合成一个可提交的编辑列表。

    保护区已存在 → replace 整块；为空 → 在末尾主体句后 insert，把标记一起写进去。
    两种情况都标 slot="M" 且 src="SLOW"（L11 的第一道闸据此放行）。
    """
    edits: list[Edit] = []
    block = (protected_block or "").strip()
    if block:
        m_old = patch.split_slots(w_cur).get("M", "")
        new_m = block if patch.SLOW_START in block else (
            f"{patch.SLOW_START}\n{block}\n{patch.SLOW_END}"
        )
        if new_m != m_old:
            if m_old:
                edits.append(Edit(op="replace", slot="M", target=m_old, content=new_m, src="SLOW"))
            else:
                edits.append(
                    Edit(op="insert_after", slot="M", target=_anchor_for_new_block(w_cur),
                         content="\n" + new_m, src="SLOW")
                )
    for e in repair_edits:
        edits.append(
            Edit(op=e.op, slot=e.slot, target=e.target, content=e.content,
                 support=e.support, src="SLOW", rationale=e.rationale, dx=e.dx,
                 seen=e.seen, category=e.category)
        )
    return edits


def write_protected_block(instructions: str, max_tokens: int) -> str:
    """把纵向指导落成保护区文本（只收口长度与格式，不改语义）。

    契约：≤ max_tokens 词；去掉标题/编号/列表前缀——保护区一旦变成"版本变更日志"，
    受试模型就读不懂了；按句子边界截断，不从半句切断。
    """
    text = re.sub(r"^\s*[-*#>\d.]+\s*", "", (instructions or "").strip(), flags=re.M)
    text = " ".join(text.split())
    if not text:
        return ""
    words = text.split()
    if len(words) <= max_tokens:
        return text
    cut = " ".join(words[:max_tokens])
    for sep in (". ", "! ", "? "):
        pos = cut.rfind(sep)
        if pos > len(cut) * 0.5:
            return cut[: pos + 1]
    return cut.rstrip(",;:") + "."


def _anchor_for_new_block(w_cur: str) -> str:
    """保护区为空时，把标记插到 S4 最后一句之后（S5 之前，§3.7 的位置约束）。"""
    slots = patch.split_slots(w_cur)
    for name in ("S4", "S3", "S2", "S1"):
        text = (slots.get(name) or "").strip()
        if text:
            return text.splitlines()[-1].strip()
    raise ValueError("w 里没有任何可用锚点（5 个槽全空），无法安放保护区")


def _parse(raw: str, w_cur: str, cfg: "Config") -> tuple[str, list[Edit]]:
    """解析 {protected_block, repairs}。两项坏掉各自降级，不互相牵连。"""
    from .reflect import _json_of, parse_edits

    data = _json_of(raw)
    block = ""
    if isinstance(data.get("protected_block"), str):
        block = write_protected_block(data["protected_block"], cfg.slow.protected_max_tokens)
    repairs: list[Edit] = []
    if isinstance(data.get("repairs"), list) and data["repairs"]:
        payload = '{"edits": ' + json.dumps(data["repairs"], ensure_ascii=False) + "}"
        repairs = parse_edits(payload, w_cur, "SLOW", cfg)
    return block, repairs
