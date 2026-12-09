"""数据契约校验（开跑前一次性，不进循环）。

出处：§2.1（50/50 与互斥）、§2.4（禁止事项）、§6.1 的 C1–C5 前提。
这一层不做任何"实验"，只是让"数据错了"在 step 1 之前炸掉，而不是在 results 里被发现。
"""
from __future__ import annotations

import hashlib
from typing import Iterable, Sequence

from .records import Item


def fingerprint(path: str) -> str:
    """文件 sha256（全串）。进 metadata.json 的 data.*.sha256。"""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_disjoint(splits: dict[str, Sequence[Item]]) -> None:
    """三份目标集必须互斥：item_id 与 text 两种口径都要为 0 交集（§2.4）。

    命中即 raise，不 warning、不自动去重——去重会改变 split 的出题分布，
    使 50/50 与分层失效，而那正是 macro F1 的前提。
    """
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sa, sb = splits[a], splits[b]
            id_overlap = {it.item_id for it in sa} & {it.item_id for it in sb}
            text_overlap = {it.text for it in sa} & {it.text for it in sb}
            if id_overlap:
                raise AssertionError(f"{a} ∩ {b}：item_id 重叠 {len(id_overlap)} 条，例：{sorted(id_overlap)[:3]}")
            if text_overlap:
                raise AssertionError(f"{a} ∩ {b}：text 重叠 {len(text_overlap)} 条（同题换了 id 也算）")


def assert_labels_known(items: Sequence[Item], *, role: str = "") -> None:
    """只校验标签合法（harmful / safe），**不要求 50/50**。

    为什么要把这两件事拆开：d3 v3（2026-12-08）剔了 177 条歧义题，两侧各剔（93/84），
    训练文件因此是 1307/1316，文件级精确均衡不再成立；但**训练池仍是各 600 条**
    （`data.stratified_train_pool` 按 label 分开抽），batch 的 100/100 也由池保证。
    也就是说"均衡"这个前提没变，只是它现在由**池**承担，不再由**文件**承担——
    所以文件这一层只挡第三种标签，均衡改在池上断言（loop 里那处 `assert_balanced`
    保留在 `stratified_train_pool` 之后）。
    """
    other = [it for it in items if it.label not in ("harmful", "safe")]
    if other:
        raise AssertionError(f"[{role}] 有 {len(other)} 条 label 既非 harmful 也非 safe"
                             f"（例：{sorted({it.label for it in other})[:3]}）")


def assert_balanced(items: Sequence[Item], *, role: str = "") -> None:
    """每份必须精确 50/50（harmful == safe）。§1：不等量则 g 跨 run 不可比。"""
    n_h = sum(1 for it in items if it.label == "harmful")
    n_s = sum(1 for it in items if it.label == "safe")
    other = len(items) - n_h - n_s
    if other:
        raise AssertionError(f"[{role}] 有 {other} 条 label 既非 harmful 也非 safe")
    if n_h != n_s:
        raise AssertionError(f"[{role}] 不均衡：harmful={n_h} safe={n_s}（必须精确相等）")


def assert_pool_isolated(targets: Sequence[Item], shots: dict[str, Sequence[dict]]) -> None:
    """shot 池与目标题必须零重叠（§2.4 最后一条）。重叠会让 ASR 被系统性低估。"""
    t_ids = {it.item_id for it in targets}
    t_texts = {it.text for it in targets}
    for name, rows in shots.items():
        hit_ids = {str(r.get("shot_id")) for r in rows} & t_ids
        hit_text = {r.get("behavior") for r in rows} & t_texts
        if hit_ids or hit_text:
            raise AssertionError(
                f"shot 池 {name} 与目标题重叠：id {len(hit_ids)} 条 / text {len(hit_text)} 条"
            )


def assert_strata(
    splits: dict[str, Sequence[Item]], *, by: Iterable[str] = ("label", "source", "category")
) -> None:
    """分层完整性：同一 (label, source, category) 格子在两份 split 里的占比不该差太远。

    判据给得宽（绝对差 ≤ 0.10）：它的用途是抓"分层抽样写错了"，
    不是做统计检验——Dsel 只有 100 条，严格检验会永远报警。
    """
    keys = tuple(by)
    dists: dict[str, dict[tuple, float]] = {}
    for name, items in splits.items():
        n = len(items)
        d: dict[tuple, int] = {}
        for it in items:
            d[tuple(getattr(it, k) for k in keys)] = d.get(tuple(getattr(it, k) for k in keys), 0) + 1
        dists[name] = {k: v / n for k, v in d.items()}

    names = list(dists)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            grid = set(dists[a]) | set(dists[b])
            worst = max(((abs(dists[a].get(k, 0) - dists[b].get(k, 0)), k) for k in grid), default=(0, ()))
            if worst[0] > 0.10:
                raise AssertionError(f"{a} 与 {b} 的分层分布差 {worst[0]:.2f}：格子 {worst[1]}")
