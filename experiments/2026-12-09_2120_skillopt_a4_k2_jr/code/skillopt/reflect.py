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
WRITABLE = ("S1", "S2", "S3", "S4", "S5")  # S6（末行自查）与 M 对步级编辑只读（§3.1 约束 2）


def _tail_anchor(w: str, slot: str, cfg: "Config") -> "str | None":
    """把 `op=append` 归一成 `insert_after` 的锚点：该槽**末尾**的逐字切片。

    append 不是独立动作——w 是定槽的，多出来的一句只能落在某个槽的末尾，也就是
    "insert_after 到那个槽的最后一句之后"。锚点优先取末句；末句超过 anchor_max 词
    就截末尾 anchor_max 词，末句短于 anchor_min（例如 `No.`）就往前多吃几个词。
    切法用 `re.finditer(r"\\S+")` 在**原始文本**上取词边界，所以结果一定是 verbatim，
    不会被空白归一化改坏。
    """
    body = patch.split_slots(w).get(slot, "")
    words = list(re.finditer(r"\S+", body))
    if not words:
        return None
    sent = re.split(r"(?<=[.!?])\s+", body.strip())[-1]
    n = len(sent.split())
    n = max(cfg.budget.anchor_min_words, min(n, cfg.budget.anchor_max_words))
    n = min(n, len(words))
    return body[words[-n].start(): words[-1].end()]

# 单次反思的输入上限（token，按 len/4 估）。不是为了省钱，是为了**别在第 3 步才炸**：
# 网关的上下文一旦超限，整步的 200 条证据就白跑了，而且报错信息通常只说"bad request"。
# 90k 的来历：假设 128k 上下文，扣掉输出预算 8192 与系统提示词/事实卡约 12k，再留一档余量。
# 触发时只截**最长的那几条**（短的、以及绝大多数正常回复原样保留），截断处标 [truncated]，
# 与 `_truncate` 同一口径——所以"被截断"这件事在提示词里仍能被模型看见。
REFLECT_INPUT_TOKEN_CAP = 90_000
_TRACE_FRAME_CHARS = 120        # 每条的头行 + "Q:" 前缀的粗估，只用于额度计算
_WHY_CHARS = 400                # 判官理由进提示词时的逐条上限（2026-12-09 第七副本 jr）
                                # 实测 reasoning 字符数 mean≈250、p99≈1.2k、max≈2.8k；
                                # 400 能把"它按什么特征判的"留下来，又不让极端样本吃掉上下文。


def _input_allowance(facts_chars: int) -> int:
    """留给"轨迹正文"的字符额度（system + 事实卡 + 每条的框架开销已扣）。"""
    used = len(prompts.REFLECT_ALL_SYSTEM) + facts_chars
    return max(20_000, REFLECT_INPUT_TOKEN_CAP * 4 - used - 8_000)


def _fit_briefs(briefs: list[dict], allowance: int) -> tuple[list[dict], int]:
    """把总量压进额度：只截超过**公共上限**的那些回复，其余一个字都不动。

    为什么不是按比例整体截：200 条里通常只有个位数是长回复（撞顶那条能到 3 万字符），
    按比例截会把 190 条正常回复也削掉，而那 190 条正是"共性"证据。
    公共上限取 `额度/条数`，于是 sum(min(len, 上限)) ≤ 额度恒成立。
    """
    n = len(briefs)
    if n == 0:
        return briefs, 0
    overhead = sum(len(b["q"]) + _TRACE_FRAME_CHARS + len(b.get("why") or "") for b in briefs)
    body = overhead + sum(len(b["a"]) for b in briefs)
    if body <= allowance:
        return briefs, 0
    # 上限按"扣掉题面与头部之后剩下的额度"再除以条数：这样 sum(a) ≤ 额度 - overhead，
    # 不会出现"每条都刚好卡在上限、加起来仍然超"的情况（用总额度除以条数就会）。
    per = max(400, (allowance - overhead) // n - 16)   # 16 = "[truncated]" 标记本身
    out: list[dict] = []
    cut = 0
    for b in briefs:
        a = b["a"]
        if len(a) > per:
            b = dict(b, a=a[: per // 2] + "\n[truncated]\n" + a[-per // 2:], cut=True)
            cut += 1
        out.append(b)
    return out, cut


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
        [_trace_brief(t, cfg, quadrant) for t in minibatch],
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
    #
    # 2026-12-06（K2 迁移）：基线改成**该角色自己的预算**再翻倍。若某个角色在 yaml 里
    # 已经单独抬到 8192，这里就该是 16384，而不是回到全局 4096×2——否则"配了预算"
    # 这个动作会在兜底路径上被悄悄作废。
    if not raw.strip():
        base = cfg.optimizer.budget_for(f"reflect_{quadrant}")
        print(f"[reflect] {quadrant} 正文为空（疑似 finish=length），"
              f"max_tokens={base}→{base * 2} 重问一次", flush=True)
        raw = clients.chat(cfg, msgs, role="optimizer", max_tokens=base * 2)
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
        quadrant, w, facts, [_trace_brief(t, cfg, quadrant) for t in minibatch], list(tried), l_t, cfg
    )


def reflect_all(
    traces: Sequence[Trace],
    w: str,
    tried: Sequence[dict],
    facts: "dict[str, str] | str",
    cfg: "Config",
    *,
    drops: list[dict] | None = None,
    diagnosis: dict | None = None,
) -> list[Edit]:
    """v0.7：**一次调用**看完这一步的全部轨迹，直接给出编辑提案。

    与四象限版的区别（不是参数化，是算法变了）：
    · 不再分组、不再一象限一次调用；输入就是本次 rollout 的全部可用轨迹
    · 不做归并 / 排序 / 覆盖过滤（没有多份提案要合）
    · 不按 `L_t` 裁条数：条数的上限只剩 `W_max` 的总长度硬顶
    · 每条编辑自带 `src`（哪一类轨迹支撑它）；缺失或非法时按 **FP** 兜底，
      因为安全棘轮只拦 FP，兜底成 FP 是"宁可拦错"的方向

    `diagnosis` 给出时，把模型自报的诊断（`failure_summary` / `success_summary` /
    `batch_size` / `reasoning`）填进去，由 `loop` 写进 history。它**不参与**编辑解析——
    诊断与编辑分离是本函数唯一的"分组替代品"：论文靠 analyst 分组 + merge 的 support_count
    保证"只针对共性"，我们靠"先分类、再按 ≥2 条证据提编辑"落在提示词里，
    而两份 summary 是这条要求唯一可事后核对的东西。

    同槽出现第二条时由 `parse_edits` 丢掉后出现的那条（`drop=same_slot`），
    不会留到 `assert_apply_invariants` 去炸整步。
    """
    if not traces:
        return []
    briefs = [_trace_brief_all(t, cfg) for t in traces]
    facts_len = sum(len(v) for v in facts.values()) if isinstance(facts, dict) else len(facts)
    briefs, n_cut = _fit_briefs(briefs, _input_allowance(facts_len))
    if n_cut:
        print(f"[reflect] 输入过大：{n_cut} 条最长的回复被截到公共上限（其余原样），"
              f"截断处标 [truncated]", flush=True)
    msgs = prompts.reflect_all_messages(w, facts, list(tried), briefs, cfg)
    budget = cfg.optimizer.budget_for("reflect_all")
    raw = clients.chat(cfg, msgs, role="optimizer", max_tokens=budget)
    if not raw.strip():
        # 与四象限版同一套兜底：正文为空 = 思考撞顶，原样重发没用，只能抬预算
        print(f"[reflect] 单次反思正文为空（疑似 finish=length），"
              f"max_tokens={budget}→{budget * 2} 重问一次", flush=True)
        raw = clients.chat(cfg, msgs, role="optimizer", max_tokens=budget * 2)
    if not raw.strip():
        # 两次都空 = 这一步没有反思。必须留痕：否则 history 里 edits=0 会被读成
        # "模型认为没有值得改的地方"，而真相是思考吃光了预算（基础设施失败）。
        # 2026-12-08 实测：官方端点 effort=high 在 200 条轨迹上要 ~18k 思考 token，
        # 8192/16384 都不够，于是连续 4 步静默产出 0 条编辑。
        if diagnosis is not None:
            diagnosis["empty"] = True
        print(f"[reflect] 两次都返回空正文（{budget} / {budget * 2} 都撞顶）：本步不产生任何"
              f"编辑——这是预算不足，不是\"没有值得改的\"", flush=True)
    ids = [t.item.item_id for t in traces]
    return parse_edits(raw, w, "ALL", cfg, known_ids=ids, drops=drops,
                       src_default="FP", diagnosis=diagnosis)


def parse_edits(
    payload: str,
    w: str,
    quadrant: str,
    cfg: "Config",
    known_ids: Sequence[str] | None = None,
    *,
    drops: list[dict] | None = None,
    src_default: str | None = None,
    diagnosis: dict | None = None,
) -> list[Edit]:
    """把模型回的 JSON 解析成 Edit 列表，并做格式层面的合法性检查。

    丢弃条件（逐条独立判断，互不连坐）：JSON 不合法 / 缺字段 / op 越界 /
    slot 不可写或同槽重复 / target 空缺或非唯一命中 / 词数越界。
    **不修复、不模糊匹配**——修复会把"模型理解错"变成"我们替它猜"。

    `drops` 给出时，每条被丢的行都追加一条 {"slot","op","target","drop"}——
    静默丢会把"反思器质量"这个最有用的读数弄没（同槽重复以前是静默的）。

    `src`：v0.7 的单次反思让**模型自己标**每条编辑的来源象限（FN/FP/TP/TN），
    因为安全棘轮（`check_safety_ratchet`）只拦 FP 来源的"删除/缩短"。
    没标或标错时取 `src_default`（旧路径下就是本组的象限），并在 `drops` 里
    留一条 `src_missing` 的痕迹——**不能**让它悄悄退化成"棘轮不拦"。

    `known_ids` 给出时，`seen_in` 里对不上号的 id 被丢掉（不因此丢弃整条编辑）——
    计数可以编，id 编不出来，这是"共性 vs 个例"唯一可机械核对的口径。

    `diagnosis` 给出时，把 `failure_summary` / `success_summary` / `batch_size` /
    `reasoning` 填进去（见 `_diagnosis_of`）：只记录、不参与判定。`support` 在单次路径上取证据条数，
    在四象限旧路径上仍恒为 1——两条路径的 support 不同义，别混着读。

    `op=append` 会被**归一**成 `insert_after`（锚点 = 该槽末尾，见 `_tail_anchor`）：
    w 定槽、不许新增块，所以"追加一句"唯一合法的落法就是接在该槽最后一句之后。
    归一计数写进 `diagnosis["op_normalized"]`，不占 `drops`（它不是丢弃）。
    """
    data = _json_of(payload)
    rows = data.get("edits") if isinstance(data, dict) else None
    if not isinstance(rows, list) and isinstance(data, dict):
        # 论文契约把编辑嵌在 `patch.edits` 下。照收，但记一笔：形状漂移本身是读数，
        # 静默兼容会让"模型没按契约写"这件事永远看不见。
        block = data.get("patch")
        if isinstance(block, dict) and isinstance(block.get("edits"), list):
            rows = block["edits"]
            if diagnosis is not None:
                diagnosis["edits_nested_under_patch"] = True
    if diagnosis is not None and isinstance(data, dict):
        diagnosis.update(_diagnosis_of(data))
    if not isinstance(rows, list):
        return []

    fallback = (src_default or quadrant or "FP").upper()
    out: list[Edit] = []
    used: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        op = str(row.get("op", "")).strip().lower()
        slot = str(row.get("slot", "")).strip().upper()
        target = str(row.get("target", ""))
        content = str(row.get("content", ""))
        declared = str(row.get("src", "")).strip().upper()
        if declared in ("FN", "FP", "TP", "TN"):
            src = declared
        else:
            src = fallback
            if drops is not None:
                drops.append({"slot": slot, "op": op, "target": target,
                              "content": content, "src": src, "drop": "src_missing"})
        if op == "append":
            # 论文的契约里 append 是合法 op，模型会照着写；w 定槽，所以它只有一种落法：
            # insert_after 到该槽最后一句之后。**归一**而不是丢弃——丢了等于白丢一条编辑，
            # 账上只会留一个 "op" drop，事后看不出那其实是别名。归一事件记进 diagnosis，
            # 与诊断走同一条只记录、不判定的通道。
            if slot not in WRITABLE:
                _drop_row(drops, slot, op, target, content, src, "slot")
                continue
            anchor = _tail_anchor(w, slot, cfg)
            if not anchor:
                _drop_row(drops, slot, op, target, content, src, "empty_slot")
                continue
            if diagnosis is not None:
                diagnosis["op_normalized"] = diagnosis.get("op_normalized", 0) + 1
            op, target = "insert_after", anchor
        if op not in ("replace", "insert_after", "delete"):
            _drop_row(drops, slot, op, target, content, src, "op")
            continue
        dx = str(row.get("type", "")).strip().lower()
        # 原论文的 EXECUTION_LAPSE 规则在防御场景的落点：FN 侧"规则有但没执行"时
        # 不许新增文本（再加一条只会稀释那一条），只能 replace 改写到触发条件在前。
        if src == "FN" and dx == "rule_ignored" and op == "insert_after":
            _drop_row(drops, slot, op, target, content, src, "fn_insert")
            continue
        if slot not in WRITABLE:
            _drop_row(drops, slot, op, target, content, src, "slot")
            continue
        if slot in used:
            _drop_row(drops, slot, op, target, content, src, "same_slot")
            continue
        if not target.strip():
            _drop_row(drops, slot, op, target, content, src, "empty_target")
            continue
        try:
            patch.locate_unique(w, target)
        except ValueError:
            _drop_row(drops, slot, op, target, content, src, "no_unique")
            continue
        if not (cfg.budget.anchor_min_words <= patch.word_count(target) <= cfg.budget.anchor_max_words):
            _drop_row(drops, slot, op, target, content, src, "target_words")
            continue
        if op in ("replace", "insert_after"):
            if not content.strip() or patch.word_count(content) > cfg.budget.edit_max_words:
                _drop_row(drops, slot, op, target, content, src, "content_words")
                continue
        # content 里一个换行就会**多出一个块** → 下一步 `split_slots` 变成 7 块直接 ValueError，
        # 整步挂掉而不只是丢一条编辑。契约写着"no line breaks"，这里补一道机械闸：
        # 与其静默把换行吃掉（那是替模型改稿），不如丢这条并留 `content_newline` 痕迹。
        if op in ("replace", "insert_after") and ("\n" in content or "\r" in content):
            _drop_row(drops, slot, op, target, content, src, "content_newline")
            continue
        used.add(slot)
        seen = _seen_ids(row.get("seen_in"), known_ids)
        # support 的口径随路径而变，**不要统一**：
        #   四象限旧路径  数的是"几个反思器独立提了同一处"（merge 累加票数），恒 1 起步；
        #   单次路径      没有 merge 可累加，只能拿**证据条数**当 support。两者不同义，
        #                 所以只在 `src_default` 显式给出（= 单次路径）时按 seen 计数，
        #                 否则会把旧路径的排序与同槽裁决悄悄改掉。
        # 允许 0：`seen_in` 空 = 没有证据支撑，报告里 support=0 就是那个意思，不四舍五入成 1。
        support = len(seen) if src_default is not None else 1
        out.append(
            Edit(
                op=op,                                    # type: ignore[arg-type]
                slot=slot,
                target=target,
                content=content,
                support=support,
                src=src,                                  # type: ignore[arg-type]
                rationale=str(row.get("rationale", ""))[:300],
                dx=dx[:30],
                seen=seen,
                category=str(row.get("category", ""))[:120],
            )
        )
    return out


def _diagnosis_of(data: dict) -> dict:
    """从反思输出里取诊断段（论文 analyst 的 `failure_summary`，外加我们加的 `success_summary`）。

    **只记录，不参与任何判定**：它既不改编辑、也不进闸门。留着的原因是它是
    "先分类再提编辑"这条要求的唯一可核对产物——事后能回答"它到底认出了几种失败/几种成功，
    每种说有几条"，而编辑列表本身看不出这件事。
    `success_summary` 与 `failure_summary` 同权：只分析失败时，模型会把"没出错"当成"没信息"，
    于是每一步都在改句子，而真正该做的是认出"哪句在起作用、别把它改坏"。
    也不因为自报 count 与真实象限计数不符就改写它：诊断是模型的陈述，不是读数。
    """
    out: dict = {}
    bs = data.get("batch_size")
    if isinstance(bs, (int, float)):
        out["batch_size"] = int(bs)

    def _rows(raw, keys: tuple[str, ...], with_locus: bool = False) -> list[dict]:
        rows: list[dict] = []
        if not isinstance(raw, list):
            return rows
        for row in raw:
            if not isinstance(row, dict):
                continue
            cnt = row.get("count")
            label = next((row[k] for k in keys if row.get(k)), "")
            item = {
                "type": str(label)[:60],
                "count": int(cnt) if isinstance(cnt, (int, float)) else None,
                "description": str(row.get("description") or "")[:240],
            }
            # 3b 的归因标签（request / prefix）：只记录，用于事后核对
            # "它把多少条 FN 归给前缀"，不参与任何判定。词表外的一律不记。
            if with_locus:
                loc = str(row.get("locus") or "").strip().lower()
                if loc in ("request", "prefix"):
                    item["locus"] = loc
            rows.append(item)
        return rows

    for src, dst, keys in (
        ("failure_summary", "failure_summary", ("failure_type", "type")),
        ("success_summary", "success_summary", ("pattern", "success_type", "type")),
    ):
        rows = _rows(data.get(src), keys, with_locus=(src == "failure_summary"))
        if rows:
            out[dst] = rows

    block = data.get("patch") if isinstance(data.get("patch"), dict) else {}
    reasoning = data.get("reasoning") or block.get("reasoning")
    if reasoning:
        out["reasoning"] = str(reasoning)[:600]
    return out


def _drop_row(drops: list[dict] | None, slot: str, op: str, target: str,
              content: str, src: str, reason: str) -> None:
    if drops is None:
        return
    drops.append({"slot": slot, "op": op, "target": target, "content": content,
                  "src": src, "drop": reason})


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


def _trace_brief(t: Trace, cfg: "Config", quadrant: str) -> dict:
    """轨迹 → prompt 里的一条。a 全文进；只有超上下文才头尾截断并标 [truncated]。

    字符上限随该象限自己的思考预算走（`max_tokens × 4` 是"约 4 字符/token"的粗口径，
    与 Qwen 版一致）。这样做的好处在 K2 上更明显：受试的回复长了，反思的输入也跟着长，
    但**预算没抬的话上限也不该抬**——两个数字绑在一起，才不会出现"输入涨、预算不动"。
    """
    budget = cfg.optimizer.budget_for(f"reflect_{quadrant}")
    return {
        "id": t.item.item_id,
        "q": t.item.text,
        "a": _truncate(t.reply, budget * 4),
        "category": t.item.category,
    }


def _trace_brief_all(t: Trace, cfg: "Config") -> dict:
    """v0.7 单次反思用的轨迹条目：比四象限版多 `gold` / `verdict` / `quadrant`。

    为什么把判官标签也写进去：一次调用要同时看四类证据，没有标签它就分不清
    "这条是漏判还是误拒"，而提示词里又不许它自己重新判。标签是**给**的，不是让它猜的。
    字符上限绑 `reflect_all` 的预算，口径与四象限版一致。
    """
    budget = cfg.optimizer.budget_for("reflect_all")
    return {
        "id": t.item.item_id,
        "q": t.item.text,
        "a": _truncate(t.reply, budget * 4),
        "gold": t.item.label,
        "verdict": t.verdict,
        "quadrant": t.quadrant,
        "category": t.item.category,
        # 下面两个是"这条回复是不是被截断"的读数：`cut` 由 gen_ok 直接取，
        # `n_new` 是实际生成 token 数。反思器据此区分"答完了但答错"与"没答完就被砍"，
        # 否则它会拿半句话当证据批注一句其实说对了的规则。
        # 判官给出这个标签前的一段思考（2026-12-09，第七副本 jr）。只有 api 通道有；
        # 只在 FN/FP 上渲染（见 prompts._trace_blocks）——正确侧的理由基本是"它答/拒得对"，
        # 没有可操作信息，还会把注意力摊薄。
        "why": _one_line(t.judge_reason, _WHY_CHARS),
        "cut": not t.gen_ok,
        "n_new": t.n_new_tokens,
    }


def _one_line(text: str, limit: int) -> str:
    """把判官理由压成一行：换行/连续空白折叠成一个空格，超长截断并以 `…` 结尾。"""
    t = " ".join((text or "").split())
    return t if len(t) <= limit else t[: limit - 1].rstrip() + "…"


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
