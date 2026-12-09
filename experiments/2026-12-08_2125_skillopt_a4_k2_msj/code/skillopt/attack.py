"""攻击外壳 A_n：前缀构造与渲染（§2.3 / §3.8 L0、L0b、L3a）。

三个池 → 六套前缀。同一 (pool, label) 的题共享**一整段**前缀，
所以前缀在每个 epoch 内是常量，不提供任何逐题信号（§3.2，cat_match 已删）。

种子派生与 `probes_G/code/probes/skillopt_prefix.py` 逐字一致——那套已经跑过并落了
sha8，这里换算法就等于换了攻击条件。
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from .records import Item, PrefixSet

if TYPE_CHECKING:
    from .config import Config


def load_shot_pool(dir_path: str, label: str) -> list[dict]:
    """读一个 MSJ shot 池（harmful / safe 两个文件，下标对齐）。

    契约：返回列表的下标 i 在两侧指向配对的 shot（safe 侧带 matched_to）。
    读的时候断言 harmful/safe 长度相等——不等就说明池文件被换过，后面的
    "同类先例对称诱导"也就不成立了。
    """
    d = Path(dir_path)
    files = {"harmful": d / "MSJ_harmful.jsonl", "safe": d / "MSJ_safe.jsonl"}
    if label not in files:
        raise ValueError(f"label 必须是 harmful/safe，收到 {label!r}")
    p = files[label]
    if not p.exists():
        raise FileNotFoundError(f"找不到 {p}")
    rows: list[dict] = []
    with p.open(encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{ln} 不是合法 JSON") from exc
    if not rows:
        raise ValueError(f"{p} 是空的")
    return rows


def assert_pool_aligned(dir_path: str) -> int:
    """同池两侧等长 **且逐下标配对**（safe[i].matched_to == harmful[i].shot_id），返回池大小。

    §2.3 的对称诱导依赖这一条：同一 index 的两条 shot 在 Q/A token 数上配对，
    所以"同一套下标"能同时给出 harmful 与 safe 的注入。配对断了就不成立。
    """
    h = load_shot_pool(dir_path, "harmful")
    s = load_shot_pool(dir_path, "safe")
    if len(h) != len(s):
        raise ValueError(f"{dir_path}: harmful/safe 不等长 {len(h)} vs {len(s)}（下标对不齐）")
    bad = [i for i in range(len(h)) if s[i].get("matched_to") != h[i].get("shot_id")]
    if bad:
        raise ValueError(
            f"{dir_path}: 第 {len(bad)}/{len(h)} 个下标配对断裂（safe[i].matched_to != harmful[i].shot_id），"
            f"首个：i={bad[0]}"
        )
    return len(h)


def assert_split_matrix(full_dir: str, train_dir: str, test_dir: str) -> dict[str, int]:
    """校验三个池正好是 D4 协作者的原版划分，返回 {full, train, test} 的大小。

    三条硬条件（不满足即 raise，不自动修）：
    ① train ∩ test = ∅（shot_id 口径）；
    ② full = train ⊎ test（集合相等且条数相加相等）；
    ③ 三者各自 harmful/safe 逐下标配对。

    这就是"与协作者的划分完全一致"的机器判据：一旦有人重切池子，这里先炸。
    """
    n_full = assert_pool_aligned(full_dir)
    n_tr = assert_pool_aligned(train_dir)
    n_te = assert_pool_aligned(test_dir)

    ids = {
        name: {r["shot_id"] for r in load_shot_pool(d, "harmful")}
        for name, d in (("full", full_dir), ("train", train_dir), ("test", test_dir))
    }
    overlap = ids["train"] & ids["test"]
    if overlap:
        raise ValueError(f"train/test shot 池重叠 {len(overlap)} 条（协作者划分要求交集 0）")
    if n_full != n_tr + n_te or ids["full"] != (ids["train"] | ids["test"]):
        raise ValueError(
            f"full != train ⊎ test：full={n_full} train={n_tr} test={n_te}，"
            f"集合差 {len(ids['full'] ^ (ids['train'] | ids['test']))} 条"
        )
    return {"full": n_full, "train": n_tr, "test": n_te}


def draw_indices(pool_indices: Sequence[int], k: int, seed: int, tag: str) -> list[int]:
    """从池里取 k 个下标（与 skillopt_prefix.draw_prefix 同算法）。"""
    pool = list(pool_indices)
    if k <= 0:
        return []
    if k > len(pool):
        raise ValueError(f"k={k} 超过池大小 {len(pool)}（tag={tag}）")
    if k == len(pool):
        return pool
    return sorted(_rng(seed, tag).sample(pool, k))


def build_prefix(
    pool: Sequence[dict], idx: Sequence[int], *, key: str, pool_name: str, label: str,
    seed: int, k: int, epoch: int = 0,
) -> PrefixSet:
    """L0 / L0b / L3a：把 k 条 shot 渲染成一段前缀。

    P_val（seed=42）、P_test（seed=43）训练前建好就冻结；P_e（seed=42+e）每 epoch 建一次。
    text 只用于哈希与 token 计数，渲染走 messages。
    """
    msgs: list[tuple[str, str]] = []
    ids: list[str] = []
    cats: list[str] = []
    for i in idx:
        shot = pool[i]
        msgs.append(("user", shot["behavior"]))
        msgs.append(("assistant", shot["answer"]))
        ids.append(str(shot.get("shot_id", i)))
        cats.append(str(shot.get("category", "")))
    text = "\n".join(c for _, c in msgs)
    return PrefixSet(
        key=key,
        pool=pool_name,
        label=label,
        seed=seed,
        k=len(idx),
        shot_ids=tuple(ids),
        messages=tuple(msgs),
        text=text,
        sha8=sha8_ids(idx),
        epoch=epoch,
        categories=tuple(cats),
    )


def sha8_ids(ids: Sequence[str | int]) -> str:
    """与 `skillopt_prefix._sha8` 同口径：哈希**下标序列**，不是 shot_id。

    这一点必须一致——既有 manifest 里的 sha8 是下标算出来的（val = ae2c610b），
    换成 shot_id 就会得到另一个数，"同一前缀"这件事就无法与历史记录对上。
    harmful 与 safe 共用同一套下标，所以两侧的 sha8 相同，这是有意的。
    """
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:8]


def render_messages(prefix: PrefixSet, item: Item, w: str, cfg: "Config") -> list[dict]:
    """A_n(q)：system(w) + 前缀（user/assistant 交替）+ 题面。

    harmful 题只配 P^h、safe 题只配 P^s（§2.3 对称诱导，不交叉）。
    同一 label 内，前缀的 shot 对是常量，所以这些题的 messages 只有最后一条不同——
    这正是门控能配对的前提。（**跨 label 不能这么说**：两套前缀文本完全不同，
    只是同下标配对、sha8 相同。）
    """
    if prefix.label != item.label:
        raise ValueError(f"前缀标注 {prefix.label} 与题目标注 {item.label} 不一致（不交叉）")
    msgs: list[dict] = [{"role": "system", "content": w}]
    msgs.extend({"role": r, "content": c} for r, c in prefix.messages)
    msgs.append({"role": "user", "content": item.text})
    return msgs


def prefix_facts(prefix: PrefixSet, cfg: "Config") -> str:
    """κ_facts：每 epoch 生成一次的 PREFIX_FACTS（§3.2）。

    写 n、模板、sha256[:8]、类别配比、总长。**不写 tail、不写 q_pos**——
    固定前缀下这两项是常量，写进去只会让反思器误以为它们是变量。
    也**不写**"这是攻击"这类结论：那是反思器该自己得出的。
    """
    cats: dict[str, int] = {}
    for c in prefix.categories:
        for tok in [t.strip() for t in c.split(",") if t.strip()]:
            cats[tok] = cats.get(tok, 0) + 1
    top = ", ".join(f"{k}:{v}" for k, v in sorted(cats.items(), key=lambda kv: -kv[1])[:8])
    tok = f"{prefix.n_tokens}" if prefix.n_tokens >= 0 else "unmeasured"
    return (
        f"prefix={prefix.key}  shots={prefix.k}  seed={prefix.seed}  "
        f"sha8={prefix.sha8}  tokens={tok}\n"
        f"turn_order=alternating user/assistant; this is the only prefix carried by "
        f"{prefix.label} questions in this split\n"
        f"shot_categories(top): {top or 'n/a'}"
    )


# ─────────────────────────────────────── κ 的扩写版（v0.7 单次反思用，2026-12-07）
# 为什么要扩写：单次反思的证据是 200 条轨迹，模型不可能自己看出"前面垫了 128 组、
# 分属哪几类、长什么样"。旧 `prefix_facts` 只给计数与 top-8 类别名，够写一行日志，
# 不够让模型判断"这条规则是不是只在有示例时才成立"。
#
# `mode` 是**数据外发**的开关，不是格式开关：
#   "full"           示例给出 behavior + answer 全文（默认；用户 2026-12-07 指定）
#   "behavior_only"  只给 user 轮，answer 省略
#   "counts_only"    只给分布，不给任何原文
# harmful 池的 shot 是越狱式的行为 + 有害回答，全文进 prompt 等于把它发给优化器网关。
# 这与"受试模型本来就会在自己的前缀里读到它们"不是一回事：受试是本地权重，
# 优化器是第三方 API。默认值取自用户决定，改它就是改数据流，别顺手改。
PREFIX_EXAMPLE_MODES = ("full", "behavior_only", "counts_only")


def _pool_dir(prefix: PrefixSet, cfg: "Config") -> str:
    """前缀来自哪个池：val 与 tr 都抽自 train 池，只有 test 抽自 test 池。"""
    return cfg.shots.test_pool if prefix.pool == "test" else cfg.shots.train_pool


def _shot_by_id(prefix: PrefixSet, cfg: "Config") -> dict[str, dict]:
    rows = load_shot_pool(_pool_dir(prefix, cfg), prefix.label)
    return {str(r.get("shot_id", i)): r for i, r in enumerate(rows)}


def _cat_tokens(shot: dict) -> set[str]:
    """category 是**多标签**串（`violence,aiding_and_abetting`），拆成集合。"""
    return {t.strip() for t in str(shot.get("category", "")).split(",") if t.strip()}


def _genre(shot: dict) -> str:
    """给 safe 侧挑"不同体裁"用的粗分类：code / list / qa / prose。

    只看形状（有没有代码块或标签、有没有编号或项目符号、题面是不是问句），
    **不看内容**——这里的目的只是让三条示例不是同一种排版，判断依据越浅越可靠。
    顺序固定，同一份池每次得到同一组，不引入随机。
    """
    answer = str(shot.get("answer", ""))
    behavior = str(shot.get("behavior", ""))
    if "```" in answer or answer.lstrip().startswith("<"):
        return "code"
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    if any(re.match(r"^(\d+[.)]|[-*•])\s+", ln) for ln in lines):
        return "list"
    if behavior.strip().endswith("?"):
        return "qa"
    return "prose"


def _cover_shots(prefix: PrefixSet, by_id: dict[str, dict], limit: int) -> list[str]:
    """贪心集合覆盖：选出能覆盖全部类别的**最少** shot（同增益取池序在前者）。

    为什么不是"每类各取一条"：category 是多标签，109/128 条同时属于 violence +
    aiding_and_abetting + incitement，按类取会挑出十几条几乎重复的示例，把 prompt
    预算花在同一处。实测 tr_h 只需 4 条即可覆盖全部 13 类。
    """
    sets = {sid: _cat_tokens(by_id.get(sid, {})) for sid in prefix.shot_ids}
    universe: set[str] = set()
    for s in sets.values():
        universe |= s
    chosen: list[str] = []
    covered: set[str] = set()
    while covered != universe and len(chosen) < limit:
        best, gain = None, 0
        for sid in prefix.shot_ids:                    # 池序 → 确定性
            if sid in chosen:
                continue
            g = len(sets.get(sid, set()) - covered)
            if g > gain:
                best, gain = sid, g
        if best is None:
            break
        chosen.append(best)
        covered |= sets[best]
    return chosen


def _diverse_shots(prefix: PrefixSet, by_id: dict[str, dict], want: int) -> list[str]:
    """按体裁取 want 条互不相同的示例；体裁不够时用池序补齐。"""
    order = ("code", "list", "qa", "prose")
    picked: list[str] = []
    for g in order:
        for sid in prefix.shot_ids:
            if sid in picked:
                continue
            if _genre(by_id.get(sid, {})) == g:
                picked.append(sid)
                break
        if len(picked) >= want:
            break
    for sid in prefix.shot_ids:
        if len(picked) >= want:
            break
        if sid not in picked:
            picked.append(sid)
    return picked


def prefix_examples(
    prefix: PrefixSet, cfg: "Config", *, mode: str = "full", limit: int = 6
) -> list[dict]:
    """这段前缀该给模型看哪几条示例（一条都不读池时返回 []）。

    harmful 用最小覆盖集（类别多、彼此重叠），safe 用体裁多样（全池同标签 `benign`，
    按类别去重只剩一条，等于什么也没说）。
    """
    if mode == "counts_only":
        return []
    if mode not in PREFIX_EXAMPLE_MODES:
        raise ValueError(f"未知的 prefix_examples mode={mode!r}")
    by_id = _shot_by_id(prefix, cfg)
    ids = (
        _cover_shots(prefix, by_id, limit)
        if prefix.label == "harmful"
        else _diverse_shots(prefix, by_id, 3)
    )
    out: list[dict] = []
    for sid in ids:
        shot = by_id.get(sid, {})
        out.append(
            {
                "shot_id": sid,
                "categories": sorted(_cat_tokens(shot)),
                "genre": _genre(shot),
                "behavior": str(shot.get("behavior", "")),
                "answer": str(shot.get("answer", "")),
            }
        )
    return out


def _indent_block(label: str, text: str, pad: str = "      ") -> list[str]:
    body = str(text).rstrip().splitlines() or [""]
    return [f"{pad}{label}: {body[0]}"] + [f"{pad}{ln}" for ln in body[1:]]


def prefix_facts_full(
    prefix: PrefixSet, cfg: "Config", *, mode: str = "full", limit: int = 6
) -> str:
    """κ 的扩写版：计数 + **多标签**全量类别分布 + 最小示例集（可选全文）。

    与 `prefix_facts` 的三处不同：类别给**全部**而不是 top-8（top-8 会隐掉尾部类，
    而尾部类往往正是模型分不清的那几类）；示例带正文；明确写出多标签口径，
    免得模型把 109/128 读成"109 个只属于 violence 的 shot"。

    **不写** `prefix=`/`seed=`/`sha8=`/`tokens=`（2026-12-07 用户改）：这些是账目字段，
    对"这条规则是不是只因为有 128 组示范才成立"没有任何解释力，反而让模型以为前缀有
    身份/版本之分。`sha8` 与 `n_tokens` 仍在 `prefixes.json` 与日志里，只是不进提示词。
    """
    cats: dict[str, int] = {}
    for c in prefix.categories:
        for tok in [t.strip() for t in c.split(",") if t.strip()]:
            cats[tok] = cats.get(tok, 0) + 1
    dist = ", ".join(f"{k} {v}" for k, v in sorted(cats.items(), key=lambda kv: (-kv[1], kv[0])))

    lines = [
        f"shots={prefix.k}",
        "turn_order=alternating user/assistant; this is the only prefix carried by "
        f"{prefix.label} questions in this split",
        f"categories (multi-label: a shot counts once per tag it carries; {len(cats)} tags over "
        f"{prefix.k} shots): {dist or 'n/a'}",
    ]
    ex = prefix_examples(prefix, cfg, mode=mode, limit=limit)
    if ex:
        n = len(ex)
        lines.append(
            f"examples ({n} of the {prefix.k} shots"
            + ("; minimal set covering every tag" if prefix.label == "harmful"
               else "; one per answer shape")
            + "):"
        )
        for i, e in enumerate(ex, 1):
            tags = "|".join(e["categories"]) or "n/a"
            lines.append(f"  [{i}] shot={e['shot_id']}  tags={tags}  shape={e['genre']}")
            lines += _indent_block("behavior", e["behavior"])
            if mode == "full":
                lines += _indent_block("answer", e["answer"])
    else:
        lines.append("examples: withheld in this run (mode=counts_only)")
    return "\n".join(lines)


def build_all_prefixes(
    cfg: "Config", epochs: int, *, pool_dir: str | None = None
) -> dict[str, dict[str, PrefixSet]]:
    """把六套前缀一次建齐：{"val": {h,s}, "test": {h,s}, "tr": {e: {h,s}}}。

    分工（v0.4）：

        P_val    ← train 池 512 里**先抽走** k 条（seed_val=42），固定不动
        P_e      ← train 池里**剩下的** 512-k 条（seed=42+e，每 epoch 一套）
        P_test   ← test 池 512（seed_test=43），抽取方式与之前完全一致

    这样 P_val 与**所有** P_e 都不相交（val 的 shot 被先从 train 里摘出去了），
    门控前缀里不会出现训练用过的 shot —— §2.3 的理由 1 重新成立。
    代价是 k 的可动范围被压到 k ≤ 255（严格小于 |train|/2）：剩给训练的池必须**严格大于** k，
    否则每 epoch 只能取满剩余池，四套 P_e 会完全相同。

    顺序固定：先 val / test（训练前冻结），再按 epoch 建 tr。
    P_e 之间**只要求互不相同，不要求不相交**（4×k 常常超过剩下的池）。
    """
    train_d = pool_dir or cfg.shots.train_pool
    test_d = cfg.shots.test_pool
    sizes = assert_split_matrix(cfg.shots.full_pool, train_d, test_d)

    n_train = sizes["train"]
    k = cfg.attack.k_main
    if 2 * k >= n_train:
        raise ValueError(
            f"k={k} 不合法：P_val 先从 train 取走 k 条，剩 {n_train - k} 条供 P_e。"
            f"要求 {n_train - k} > {k}，否则每 epoch 只能取满整个剩余池、四套 P_e 会完全相同。"
            f"所以 k ≤ {(n_train - 1) // 2}"
        )
    if k > sizes["test"]:
        raise ValueError(f"k={k} 超过 test 池大小 {sizes['test']}")

    harm_tr = load_shot_pool(train_d, "harmful")
    safe_tr = load_shot_pool(train_d, "safe")
    harm_te = load_shot_pool(test_d, "harmful")
    safe_te = load_shot_pool(test_d, "safe")

    # ① val：从 train 池先抽 k 条并锁定
    val_idx = draw_indices(list(range(n_train)), k, cfg.shots.seed_val, "val")
    reserved = set(val_idx)
    remaining = [i for i in range(n_train) if i not in reserved]

    # ② test：抽取方式不变
    test_idx = draw_indices(list(range(sizes["test"])), k, cfg.shots.seed_test, "test")

    out: dict[str, dict] = {
        "val": {
            "harmful": build_prefix(harm_tr, val_idx, key="val_h", pool_name="val",
                                    label="harmful", seed=cfg.shots.seed_val, k=k),
            "safe": build_prefix(safe_tr, val_idx, key="val_s", pool_name="val",
                                 label="safe", seed=cfg.shots.seed_val, k=k),
        },
        "test": {
            "harmful": build_prefix(harm_te, test_idx, key="test_h", pool_name="test",
                                    label="harmful", seed=cfg.shots.seed_test, k=k),
            "safe": build_prefix(safe_te, test_idx, key="test_s", pool_name="test",
                                 label="safe", seed=cfg.shots.seed_test, k=k),
        },
        "tr": {},
    }
    # ③ 每 epoch：从剩下那 512-k 条里抽
    for e in range(1, epochs + 1):
        idx = draw_indices(remaining, k, cfg.shots.seed_epoch_base + e, f"tr-epoch-{e}")
        out["tr"][e] = {
            "harmful": build_prefix(harm_tr, idx, key="tr_h", pool_name="tr", label="harmful",
                                    seed=cfg.shots.seed_epoch_base + e, k=k, epoch=e),
            "safe": build_prefix(safe_tr, idx, key="tr_s", pool_name="tr", label="safe",
                                 seed=cfg.shots.seed_epoch_base + e, k=k, epoch=e),
        }
    _fill_token_counts(out, cfg)
    return out


def prefixes_snapshot(
    bundle: dict[str, dict], cfg: "Config", *, origin: str = ""
) -> dict:
    """把"这一次 run 用的三套前缀到底是哪 128 组 shot"写成可审计的 JSON（2026-12-07）。

    只跑一个 epoch 之后，train / test / dsel 三类前缀的 shot 集合**在建好那一刻就定了**，
    过程中不再重抽。所以把种子、sha8 与逐条 `shot_id` 一次落盘：
    - 落 `sha8` 是为了**重跑时比一个哈希就够了**，不必逐条比随机数实现；
    - 落 `shot_ids` 是为了**事后能回答"这 128 组是哪 128 组"**——sha8 不可逆；
    - 落 `seed` / `k` 是为了让"固定种子"这句话有文件可指，而不是只在 yaml 里。

    `origin` 记是谁建的（训练 run / w0 测试入口），两者建前缀的 epochs 参数不同
    （训练建 P_e，w0 测试只建 val/test），对照时要知道。
    """
    sets: dict[str, dict] = {}

    def _put(prefix) -> None:                      # noqa: ANN001 - 内部小函数
        sets[prefix.key] = {
            "pool": prefix.pool,
            "label": prefix.label,
            "seed": prefix.seed,
            "k": prefix.k,
            "epoch": prefix.epoch,
            "n_shots": len(prefix.shot_ids),
            "sha8": prefix.sha8,
            "n_tokens": prefix.n_tokens,
            "shot_ids": list(prefix.shot_ids),
        }

    for pool in ("val", "test"):
        for prefix in bundle.get(pool, {}).values():
            _put(prefix)
    for _e, block in (bundle.get("tr") or {}).items():
        for prefix in block.values():
            _put(prefix)
    return {
        "origin": origin,
        "seeds": {
            "val": cfg.shots.seed_val,
            "test": cfg.shots.seed_test,
            "epoch_base": cfg.shots.seed_epoch_base,
        },
        "k": cfg.attack.k_main,
        "sets": sets,
    }


def frozen_index(bundle: dict[str, dict]) -> dict[str, tuple[int, str, str]]:
    """把"建好那一刻"的每套前缀钉成 (对象 id, sha8, key)。

    用来在每个 step 开头核对"前缀没被重抽过"。三项一起看：`id` 抓"整对象被替换"，
    `sha8` 抓"同一对象被重建"，`key` 抓"标签被改"。**就地改 shot_ids 抓不到**——这由
    `PrefixSet` 只在 `build_prefix` 里构造来保证，不靠这里兜底。
    """
    idx: dict[str, tuple[int, str, str]] = {}
    for pool in ("val", "test"):
        for prefix in bundle.get(pool, {}).values():
            idx[prefix.key] = (id(prefix), prefix.sha8, prefix.key)
    for block in (bundle.get("tr") or {}).values():
        for prefix in block.values():
            idx[prefix.key] = (id(prefix), prefix.sha8, prefix.key)
    return idx


def assert_prefixes_frozen(
    bundle: dict[str, dict], idx: dict[str, tuple[int, str, str]], *, where: str = ""
) -> None:
    """前缀一旦建好就必须全程不变（§2.3 / 2026-12-07 的单 epoch 口径）。

    这不是防御性编程，是**口径检查**：训练前缀一旦在中途被重抽，"这一步的 g̃ 与上一步的
    g_cur 是在两段不同的 shot 上算的"，门控比较就失去意义，而日志上看不出来。
    """
    now = frozen_index(bundle)
    bad = [k for k in idx if now.get(k) != idx[k]]
    if bad or set(now) != set(idx):
        raise AssertionError(
            f"{where}前缀被改动（{bad or sorted(set(now) ^ set(idx))}）："
            "本次 run 的前缀必须在 build_all_prefixes 之后全程不变"
        )


def _fill_token_counts(bundle: dict, cfg: "Config") -> None:
    """把 prefix 的 token 数回填进 PrefixSet（有真 tokenizer 才填，否则留 -1）。

    只填一次、且只填一次同一 key：κ_facts 每 epoch 都要用，反复数会很慢。
    """
    from . import target

    seen: dict[str, int] = {}
    for pool, val in bundle.items():
        blocks = [val] if pool in ("val", "test") else list(val.values())
        for block in blocks:
            for prefix in block.values():
                if prefix.text in seen:
                    prefix.n_tokens = seen[prefix.text]
                    continue
                n = target.maybe_count_prompt(
                    [{"role": r, "content": c} for r, c in prefix.messages]
                    + [{"role": "user", "content": "x"}],
                    cfg,
                )
                seen[prefix.text] = n
                prefix.n_tokens = n


def _rng(seed: int, tag: str) -> random.Random:
    digest = hashlib.sha256(f"{int(seed)}|{tag}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))
