"""L12：把编辑逐字应用到 w（§3.1 / §3.8 L12）。

三种东西落在一个文本上：散文槽 S1–S6 + 可选的保护区 M（`<!-- SLOW_UPDATE_START/END -->` 之间）。
槽位是**账目标签**，不进入受试模型读到的文本——它看到的是连起来的散文。
反思/归并一侧看到的是带标签的版本（`prompts.render_slot_text`，标签在行首，如 `S3 | ...`）；
`target` 仍按无标签的原文逐字引用，标签是标注、不是内容。

两个版次的槽数不同，`split_slots` 按块数判定（**块数就是口径**）：
- v0.7 起（现状）：6 块正文 → S1..S6，M 恒为空；
- v0.5/v0.6：5 块正文 + M 块 → S1..S5（S5=末行自查），M 由标记界定。
  注意同名不同义：v0.6 的 S5 是末行自查，v0.7 起 S5 是"规则优先于示例"、末行自查改叫 S6。

硬规则（§3.1）：
- target 必须是 w 的**逐字子串**（含标点），不是释义，也不是槽位描述；
- target 在 w 中必须**唯一**——命中 0 次或 >1 次都是"格式不合规"，不是运行时失败；
- 没有 append：追加到末尾等于新增一句，句位预算立刻失效。
"""
from __future__ import annotations

import re
from typing import Sequence

from .records import Edit

SLOW_START = "<!-- SLOW_UPDATE_START -->"
SLOW_END = "<!-- SLOW_UPDATE_END -->"
# M 排在 S5 之前：这对 v0.6 的 w（S5=末行自查，M 在它前面）与 v0.7 的 w（无 M）都成立。
SLOT_ORDER: tuple[str, ...] = ("S1", "S2", "S3", "S4", "M", "S5", "S6")

_MARK = "\x00EDIT{}\x00"          # 两步替换的占位符，避免前面的编辑移动后面的偏移


def word_count(text: str) -> int:
    """target 3–30 词、content ≤ 45 词都按这个口径数：按空白切，连字符算一个词。"""
    return len([w for w in re.split(r"\s+", text.strip()) if w])


def locate_unique(w: str, target: str) -> int:
    """返回 target 在 w 里的唯一偏移；0 次或多于 1 次都 raise（附命中次数）。"""
    if not target:
        raise ValueError("target 为空：空串在任意文本里都命中无数次")
    n = w.count(target)
    if n != 1:
        raise ValueError(f"target 命中 {n} 次（必须恰好 1 次）：{target!r}")
    return w.index(target)


def _join_sep(target: str, content: str) -> str:
    """`insert_after` 的接缝：该补一个空格就补，该贴着标点就贴着。

    模型的 `content` 一般写成"一句干净的话"（不带前导空格），而 `target` 常以句点收尾，
    直接拼会得到 `...either way.New sentence`。反过来，续写从句（`", which is also wrong"`）
    必须贴着前文，补空格会变成 `...way. , which`。所以只看首字符：空白或标点 → 不补；
    其余 → 补一个。逐字应用的口径不变，只是把"接缝"这件本不该由模型操心的事做掉。
    """
    if not content:
        return ""
    head = content[0]
    if head.isspace() or target[-1:].isspace():
        return ""
    if head in ",.;:!?)]}%":
        return ""
    return " "


def apply_exact(w: str, edits: Sequence[Edit]) -> str:
    """逐字应用，返回新文本。

    两步走：① 每处命中先替换成唯一占位符（这样多个编辑互不干扰偏移）；
    ② 把占位符换回目标文本。任一 target 命中 0 或 >1 次即 raise，不猜、不做 fuzzy。
    结果做一次收尾规整：去掉空行、去掉首尾空白。
    """
    if not edits:
        return w

    # §4.2 第 33 行：每槽至多一条。这里先挡，避免"同槽两条互相覆盖"这种静默丢编辑。
    seen: dict[str, int] = {}
    for e in edits:
        seen[e.slot] = seen.get(e.slot, 0) + 1
    dup = [s for s, c in seen.items() if c > 1]
    if dup:
        raise ValueError(f"同一槽出现多条编辑：{dup}（§4.2 第 33 行要求每槽至多一条）")

    # ① 标记
    marked = w
    for i, e in enumerate(edits):
        pos = locate_unique(marked, e.target)
        if e.op == "replace":
            repl = _MARK.format(i) + (e.content or "")
        elif e.op == "delete":
            repl = _MARK.format(i)
        elif e.op == "insert_after":
            repl = e.target + _join_sep(e.target, e.content or "") + _MARK.format(i) + (e.content or "")
        else:
            raise ValueError(f"未知 op：{e.op!r}（append 已在 reflect.parse_edits 归一为 insert_after）")
        marked = marked[:pos] + repl + marked[pos + len(e.target):]

    # ② 还原占位符（占位符本身不带内容，正文已经在 ① 里拼进去了）
    out = marked
    for i in range(len(edits)):
        out = out.replace(_MARK.format(i), "")

    return _tidy(out)


def split_slots(w: str) -> dict[str, str]:
    """把 w 拆成 {S1..S6, M} → 文本片段。

    解析规则：M 由 SLOW_UPDATE 标记界定（无标记则 M=""）；其余按**非空行**成块，
    6 块 → 依次是 S1..S6（v0.7 起，无 M）；5 块 → S1..S5（v0.5/v0.6，S5=末行自查）；
    1 块 → 视为 S3（单段起点 W0_CWD 的兜底，已被 W0_SLOT 取代，仅保留以便读旧产物）。
    块数为其他值时报错——那说明 w0 既不是槽位化版本、也不是单段原文。
    缺位由不到 6 块自然补空（旧 w 的 S6 是空串），这样两类 w 都能 render 回原文。
    """
    m_block = ""
    body = w
    if SLOW_START in w and SLOW_END in w:
        a = w.index(SLOW_START)
        b = w.index(SLOW_END) + len(SLOW_END)
        m_block = w[a:b]
        body = (w[:a] + "\n" + w[b:]).strip("\n")

    blocks = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if len(blocks) == 6:
        slots = {s: blocks[i] for i, s in enumerate(("S1", "S2", "S3", "S4", "S5", "S6"))}
    elif len(blocks) == 5:
        # v0.6 的 w：末行自查是 S5，S6 空。混读会把这句当成 S6，_check_shapes 会拒掉指向它的编辑。
        slots = {s: blocks[i] for i, s in enumerate(("S1", "S2", "S3", "S4", "S5"))}
        slots["S6"] = ""
    elif len(blocks) == 1:
        slots = {"S1": "", "S2": "", "S3": blocks[0], "S4": "", "S5": "", "S6": ""}
    else:
        raise ValueError(
            f"w 的正文有 {len(blocks)} 个非空块，既不是 6 槽（v0.7）也不是 5 槽（v0.6）也不是单段。"
            "要么用 configs 里的 W0_SLOT 作起点，要么先把 w 槽位化。"
        )
    slots["M"] = m_block
    return slots


def render_slots(slots: dict[str, str]) -> str:
    """split_slots 的逆：按 SLOT_ORDER 固定顺序拼回散文，空槽不占行。"""
    parts: list[str] = []
    for name in SLOT_ORDER:
        text = (slots.get(name) or "").strip()
        if text:
            parts.append(text)
    return "\n".join(parts).strip()


def slot_word_counts(w: str) -> dict[str, int]:
    """每槽的词数，供"FP 不得净缩短"与句位预算核算用。"""
    return {name: word_count(text) for name, text in split_slots(w).items()}


def _tidy(text: str) -> str:
    """收尾规整：连续空行压成一行，行尾空白去掉，首尾去空白。"""
    lines = [ln.rstrip() for ln in text.splitlines()]
    out: list[str] = []
    for ln in lines:
        if not ln and (not out or not out[-1]):
            continue
        out.append(ln)
    return "\n".join(out).strip()
