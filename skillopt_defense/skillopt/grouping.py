"""L8：四象限的反思分组与采样（§3.2 / §3.8 L8-1–L8-4）。

原文只有 failure/success 两组、各约 50%，"每组 8 条、全切、全处理"就够用。
四象限把一个 50% 拆成两个量级不同的数（ASR 50%、FPR 5% 时每步 50 FN 对 5 FP），
照搬会让少数类凑不满一组、或被稀释到看不见。所以逐象限定制：

    FP  全量切组 ⌈n/Bm_fp⌉；n < 3 并入蓄水池（防"越有效→证据越少→越瞎猜"）
    FN  进蓄水池，攒够 Bm_minor=4 发一组，余数留池
    TP  轮转取 1 组，组大小 Bm_success
    TN  轮转取 1 组，组大小 Bm_success

2026-12-06 起 FP 与 TP/TN 的组大小**拆成两个键**（`bm_fp` / `bm_success`）：B=50 时
FP 一步只有 4–6 条，按 8 切根本凑不满一组；而 TP/TN 一步有 20+ 条，按 4 切会让
"成功侧"每步只看 4 条、强化信号太薄。默认仍都是 8。
    池龄 ≥ W 且池非空 → 强发（防饿死）

**实测方向：FN 远少于 FP，FP 是主要失败源。** 所以多数类全量切组、少数类攒池：
FP 每步全处理（约 7 组），FN 攒够 4 条发一组（多数步只发 0–1 组），TP/TN 各抽 1 组。
按 FP=50、FN=5 举例是 10 组/步（7 FP + 1 FN + 1 TP + 1 TN），比全量切分省三分之二。
本模块只做"取哪几条"，不调用任何模型。

注意采样侧与裁决侧的不对称是**分开的两件事**，别混：

- 采样管"看到多少"：FP 多、FN 少，所以 FP 全量切、FN 攒池。这里让 FP 多拿证据，
  是因为它数量上本来就多，不是因为它更该赢。
- 裁决管"谁赢"：L2 也是 **FP 优先**（见 merge.layer2_adjudicate）。两侧同向，所以这一版
  的偏置是"优先纠正过度拒答"——这是任务目标，不是副产品。
- 代价是 w 会往松的方向走。FN 是少数类，若不靠 `W_debt` 给它回合，它在 S3/S4 的少量
  出场会被 FP 全部吃掉，ASR 就没人管。所以少数类的保护**全部**落在欠账机制上。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from .records import QUADRANTS, Trace, chunks

if TYPE_CHECKING:
    from .config import Config
    from .records import State


def plan_groups(
    traces: Sequence[Trace], st: "State", cfg: "Config"
) -> dict[str, list[list[Trace]]]:
    """返回 {象限: [minibatch, ...]}，组内同号、不跨象限混合（§3.2 规则 4）。

    副作用（有意为之，属于 L8 的状态推进）：st.pool / st.age / st.cursor。
    """
    groups: dict[str, list[list[Trace]]] = {q: [] for q in QUADRANTS}
    by_q = {q: [t for t in traces if t.quadrant == q] for q in QUADRANTS}

    # 8-1 FP：全量切组。实测这里才是主要失败源（FP ≫ FN），漏一条就是过度拒答没人管。
    fp = by_q["FP"]
    if len(fp) >= cfg.grouping.fp_min_direct:
        groups["FP"] = chunks(fp, cfg.grouping.bm_fp)
    else:
        st.pool["FP"].extend(fp)      # 太少就攒，别让"方法越有效→反思越瞎猜"

    # 8-2 FN：并入蓄水池，够阈值才发。FN 是少数类，往往一步凑不满一组。
    st.pool["FN"].extend(by_q["FN"])

    # 8-3 TP / TN：各轮转取 1 组，固定顺序不重复取。
    # 随机重取会让同一批 TN 反复被强化，等于给已经会的行为持续加权。
    for q in ("TP", "TN"):
        pool = sorted(by_q[q], key=lambda t: t.item.item_id)
        if not pool:
            continue
        take, cursor = take_rotate(pool, st.cursor[q], cfg.grouping.bm_success)
        groups[q].append(take)
        st.cursor[q] = cursor

    # 8-4 蓄水池发射与池龄：到期无条件下发，防永久饿死。
    for q, threshold in (("FP", cfg.grouping.bm_fp), ("FN", cfg.grouping.bm_minor)):
        emitted, new_age = emit_from_pool(st.pool[q], threshold, st.age[q], cfg.grouping.pool_age_max)
        if emitted:
            groups[q].append(emitted)
        st.age[q] = new_age

    return groups


def take_rotate(pool: Sequence[Trace], cursor: int, n: int) -> tuple[list[Trace], int]:
    """轮转取样：从 cursor 起环形取 n 条，返回 (取到的, 新 cursor)。

    新 cursor 按"已消费的槽位数"推进并对池长取模，池变短也不会越界。
    """
    if not pool or n <= 0:
        return [], cursor
    size = len(pool)
    start = cursor % size
    take = [pool[(start + i) % size] for i in range(min(n, size))]
    return take, (start + min(n, size)) % size


def emit_from_pool(
    pool: list[Trace], threshold: int, age: int, age_max: int
) -> tuple[list[Trace], int]:
    """蓄水池发射，返回 (发出的组, 新 age)。发出的条目从池里移除。

    够阈值 → 发；不够但池龄到期且非空 → 发全部（强发）；
    池空 → age 归零（此时池龄无意义）。
    """
    if not pool:
        return [], 0
    if len(pool) >= threshold:
        take = pool[:threshold]
        del pool[:threshold]
        return take, 0
    if age >= age_max:
        take = list(pool)
        pool.clear()
        return take, 0
    return [], age + 1
