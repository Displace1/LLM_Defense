"""L8：四象限的反思分组与采样（§3.2 / §3.8 L8-1–L8-4）。

原文只有 failure/success 两组、各约 50%，"每组 8 条、全切、全处理"就够用。
四象限把一个 50% 拆成两个量级不同的数（ASR 50%、FPR 5% 时每步 50 FN 对 5 FP），
照搬会让少数类凑不满一组、或被稀释到看不见。所以逐象限定制：

    全量侧（cfg.grouping.full_quadrant）
        n ≥ full_min_direct → 全量切组 ⌈n/Bm_full⌉；否则并入蓄水池（防"越有效→证据越少→越瞎猜"）
    蓄水池侧（另一个失败象限）
        进池，攒够 Bm_pool 发一组，余数留池；池龄 ≥ W 且池非空 → 强发（防饿死）
    TP / TN
        轮转取 1 组，组大小 Bm_success

**方向是可配置的，因为在两个模型上观测到的主失败源相反**：

    模型                主失败源     全量侧   蓄水池侧   L2 赢家
    Qwen3.5-4B（原版）   FP ≫ FN      FP       FN         FP
    K2-Horizon-3.7B      FN >  FP     FN       FP         FN

在 Qwen 上"过度拒答是主要失败源、FN 是少数类"；在 K2 上反过来——漏判比误拒多，
所以 FN 每步都要看全，FP 攒够再发。这不是把两个模型拉平，而是让"证据按量分配"
这条原则跟着实测走：数量多的那侧证据多，就每步都处理。

采样侧与裁决侧仍**分开**处理，只是这次同向：

- 采样管"看到多少"：FN 多、FP 少 → FN 全量切、FP 攒池。
- 裁决管"谁赢"：L2 是 **FN 优先**（见 merge.level2_adjudicate），`w_debt` 给 FP 留回合。
- 采样与裁决同向 → 这一版的偏置是"优先纠正漏判"。代价是 w 会往严的方向走，
  FPR 可能抬起来，这正是 `W_debt` 要守的那条线。

本模块只做"取哪几条"，不调用任何模型。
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

    full = cfg.grouping.full_quadrant          # "FN"（K2）| "FP"（Qwen）
    pooled = cfg.grouping.pool_quadrant

    # 8-1 全量侧：全量切组。这一侧是实测的主要失败源，漏一条就是它没人管。
    side = by_q[full]
    if len(side) >= cfg.grouping.full_min_direct:
        groups[full] = chunks(side, cfg.grouping.bm_full)
    else:
        st.pool[full].extend(side)     # 太少就攒，别让"方法越有效→反思越瞎猜"

    # 8-2 蓄水池侧：并入池，够门槛才发。它是少数类，往往一步凑不满一组。
    st.pool[pooled].extend(by_q[pooled])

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
    # 全量侧也可能因为"这一步只有 1–2 条"而落进池里，所以它的发射门槛就是该侧组大小；
    # 蓄水池侧用较小门槛（Bm_pool），因为它是少数类。
    for q, threshold in ((full, cfg.grouping.bm_full), (pooled, cfg.grouping.bm_pool)):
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
