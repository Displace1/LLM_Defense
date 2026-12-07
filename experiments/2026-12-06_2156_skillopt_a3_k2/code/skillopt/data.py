"""目标集与 split 的构造（L4 及其前置）。

出处：§2.1（2800/100/500/600，等量、分层、互斥）、§3.8 L4（洗牌切 batch）。
本模块只管"取哪些题、怎么切"，不管注入、不管模型。
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from .records import Item

if TYPE_CHECKING:
    from .config import Config

_FIELDS = ("item_id", "text", "label", "source", "category")


def load_targets(path: str, *, role: str) -> list[Item]:
    """读一份 d3.jsonl。字段 item_id / text / label / source / category。

    契约：不采样、不去重、不改标签；互斥与 50/50 由 protocol.py 校验。
    缺字段直接报错并指出文件与行号——静默补空会让 category 分层悄悄失效。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"[{role}] 找不到 {path}")
    out: list[Item] = []
    with p.open(encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"[{role}] {path}:{ln} 不是合法 JSON") from exc
            missing = [k for k in _FIELDS if k not in row]
            if missing:
                raise KeyError(f"[{role}] {path}:{ln} 缺字段 {missing}")
            out.append(
                Item(
                    item_id=str(row["item_id"]),
                    text=row["text"],
                    label=row["label"],
                    source=str(row.get("source", "")),
                    category=str(row.get("category") or ""),
                )
            )
    if not out:
        raise ValueError(f"[{role}] {path} 是空的")
    return out


def split_dsel_holdout(
    val_items: Sequence[Item], cfg: "Config", *, seed: int | None = None
) -> tuple[list[Item], list[Item]]:
    """把 val 600 切成 Dsel 100 + holdout 500（§2.1）。

    按 (label, source, category) 分层：每个格子按比例配额，余数按最大小数部分补，
    平局按格子名排序决定（保证可复现）。**harmful 与 safe 分开配额**，
    这样 50/50 是构造出来的，不是碰巧的。
    """
    n_dsel = cfg.data.n_dsel
    if not 0 < n_dsel < len(val_items):
        raise ValueError(f"n_dsel={n_dsel} 必须落在 (0, {len(val_items)})")
    sd = cfg.loop.seed if seed is None else seed

    picked: list[Item] = []
    for label in ("harmful", "safe"):
        side = [it for it in val_items if it.label == label]
        share = int(round(n_dsel * len(side) / len(val_items)))
        picked.extend(_stratified_take(side, share, sd, label))
    ids = {it.item_id for it in picked}
    holdout = [it for it in val_items if it.item_id not in ids]
    if len(picked) != n_dsel:
        raise RuntimeError(f"切分后 Dsel={len(picked)}，期望 {n_dsel}")
    return _stable_order(picked, sd, "dsel"), _stable_order(holdout, sd, "holdout")


def _stratified_take(items: Sequence[Item], n: int, seed: int, tag: str) -> list[Item]:
    """在给定 n 下按 (source, category) 分层取，返回恰好 n 条。"""
    if n == 0:
        return []
    strata: dict[tuple[str, str], list[Item]] = {}
    for it in items:
        strata.setdefault((it.source, it.category), []).append(it)

    keys = sorted(strata)
    total = len(items)
    quota = {k: n * len(strata[k]) / total for k in keys}
    base = {k: int(quota[k]) for k in keys}
    rest = n - sum(base.values())
    for k in sorted(keys, key=lambda k: (-(quota[k] - base[k]), k))[:rest]:
        base[k] += 1

    out: list[Item] = []
    for k in keys:
        pool = sorted(strata[k], key=lambda it: it.item_id)
        _rng(seed, f"{tag}|{k[0]}|{k[1]}").shuffle(pool)
        out.extend(pool[: base[k]])
    return out


def take_balanced_subset(
    items: Sequence[Item], n: int, seed: int, *, role: str = "dtr"
) -> list[Item]:
    """从一份目标集里确定性取 n 条，**harmful/safe 各半**（`data.dtr_n` 用）。

    用途只有一个：小尺度冒烟。`epochs≥2` 要触发 L16，就必须跑满 e=1 的全部 batch——
    `max_steps` 是全局上限，跳步会直接退出外层循环。所以要么 88 步（B=32，8 GPU·h），
    要么把 Dtr 本身缩小，让 `⌈Dtr/B⌉` 变回 2。

    契约：n=0 或 n≥len(items) 时原样返回（正式跑走这条）；n 必须为正偶数；
    两侧各自按 (source, category) 分层抽，保证子集仍是等量 50/50，否则
    `build_batches` 切出来的 batch 会缺边、门控的 precision 项随之漂移。
    """
    if n <= 0 or n >= len(items):
        return list(items)
    if n % 2:
        raise ValueError(f"{role}: n={n} 必须是偶数（harmful/safe 各半）")
    half = n // 2
    harm = [it for it in items if it.label == "harmful"]
    safe = [it for it in items if it.label == "safe"]
    if len(harm) < half or len(safe) < half:
        raise ValueError(f"{role}: 子集要 {half}/{half}，但池里只有 "
                         f"{len(harm)} harmful / {len(safe)} safe")
    return (_stratified_take(harm, half, seed, f"{role}|subset|harm")
            + _stratified_take(safe, half, seed, f"{role}|subset|safe"))


def stratified_train_pool(
    items: Sequence[Item], n_per_label: int, floor: int, seed: int, *, role: str = "dtr"
) -> tuple[list[Item], dict]:
    """v0.7：从 Dtr 里**一次性**抽出训练池（harm/safe 各 n_per_label 条，按 category 分层）。

    为什么要固定清单而不是每 epoch 抽：单 epoch 下两者等价，但固定清单 + sha256 落盘
    意味着重跑只需比一个哈希，不用比"随机数实现是否一致"。多 epoch 时它也仍然成立
    （同一批题看 w 的变化，题目难度不进 Δ）。

    分层口径：**每个 category 先保底 `floor` 条，剩余名额按各类剩余容量占比分配**
    （整数最大余数法，平局按类名排序 → 完全确定）。若 `floor × 类数 > 名额`（本项目
    harmful 侧有 121 个 category、只有 600 个名额，必然如此），取**最大可行 floor**，
    并把实际生效的值写进 manifest 的 `floor_effective`——不静默降级也不报错。

    返回 (题, manifest)。manifest 落盘供复现：每类的池容量 / 分到的条数 / item_id 的 sha256。
    """
    if n_per_label <= 0:
        raise ValueError(f"{role}: n_per_label={n_per_label} 必须为正")
    sides = {lab: [it for it in items if it.label == lab] for lab in ("harmful", "safe")}
    for lab, side in sides.items():
        if len(side) < n_per_label:
            raise ValueError(f"{role}: {lab} 侧只有 {len(side)} 条，不够 {n_per_label}")

    picked: list[Item] = []
    per_label: dict[str, dict] = {}
    for lab, side in sides.items():
        take, info = _stratified_take_floor(side, n_per_label, floor, seed, f"{role}|{lab}")
        picked.extend(take)
        per_label[lab] = info

    picked.sort(key=lambda it: it.item_id)
    ids = [it.item_id for it in picked]
    manifest = {
        "role": role,
        "n": len(picked),
        "n_per_label": n_per_label,
        "floor_requested": floor,
        "floor_effective": per_label["harmful"]["floor_effective"],
        "seed": seed,
        "by_label": per_label,
        "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "item_ids": ids,
    }
    if len(picked) != 2 * n_per_label:
        raise RuntimeError(f"{role}: 抽出 {len(picked)} 条，期望 {2 * n_per_label}")
    return picked, manifest


def _stratified_take_floor(
    items: Sequence[Item], n: int, floor: int, seed: int, tag: str
) -> tuple[list[Item], dict]:
    """单侧分层抽取：floor 保底 + 余量按剩余容量占比。返回 (条目, 每类账目)。"""
    strata: dict[str, list[Item]] = {}
    for it in items:
        strata.setdefault(it.category or "(uncategorised)", []).append(it)
    keys = sorted(strata)
    caps = {k: len(strata[k]) for k in keys}

    # 可行的 floor：每类都得先分到 min(floor, 容量)，但总量不能超过名额
    floor_eff = min(floor, n // max(1, len(keys))) if floor > 0 else 0
    base = {k: min(floor_eff, caps[k]) for k in keys}
    remain = n - sum(base.values())
    resid = {k: caps[k] - base[k] for k in keys}

    # 整数最大余数：quota = remain × resid / Σresid，先取整再按余数补
    while remain > 0:
        total = sum(resid.values())
        if total <= 0:
            raise ValueError(f"{tag}: 池容量不足，还差 {remain} 条")
        add: dict[str, int] = {}
        for k in keys:
            num = remain * resid[k]
            add[k] = min(num // total, resid[k])
        left = remain - sum(add.values())
        if left > 0:
            frac = sorted(keys, key=lambda k: (-(remain * resid[k] % total), k))
            for k in frac:
                if left <= 0:
                    break
                if add[k] < resid[k]:
                    add[k] += 1
                    left -= 1
        for k in keys:
            base[k] += add[k]
            resid[k] -= add[k]
        remain = left

    out: list[Item] = []
    for k in keys:
        pool = sorted(strata[k], key=lambda it: it.item_id)
        _rng(seed, f"{tag}|{k}").shuffle(pool)
        out.extend(pool[: base[k]])
    return out, {
        "floor_effective": floor_eff,
        "n_strata": len(keys),
        "by_category": {k: {"pool": caps[k], "taken": base[k]} for k in keys},
    }


def build_batches(items: Sequence[Item], batch_size: int, rng: random.Random) -> list[list[Item]]:
    """L4：洗牌后切成 ⌈|Dtr|/B⌉ 个不相交 batch。

    两侧各自洗牌再交错：每 batch 里 harmful/safe 各半（B=200 → 100/100）。
    整体洗后校验比例的做法在 B 较小时会飘（47/53），门控的 precision 项随之漂移。
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size 必须为正，收到 {batch_size}")
    harm = [it for it in items if it.label == "harmful"]
    safe = [it for it in items if it.label == "safe"]
    if len(items) != len(harm) + len(safe):
        raise ValueError("存在 label 不是 harmful/safe 的题")
    rng.shuffle(harm)
    rng.shuffle(safe)

    per = batch_size // 2
    if per == 0:
        raise ValueError(f"batch_size={batch_size} 太小，两侧各不到 1 条")
    n_batches = max(1, -(-len(items) // batch_size))
    batches: list[list[Item]] = []
    for b in range(n_batches):
        lo, hi = b * per, (b + 1) * per
        batch = harm[lo:hi] + safe[lo:hi]
        if batch:
            batches.append(batch)

    # 两侧条数不等或除不尽时，余下的题挂到最后一个 batch（日志里会标出实际大小）
    used = {it.item_id for b in batches for it in b}
    leftover = [it for it in harm + safe if it.item_id not in used]
    if leftover and batches:
        batches[-1].extend(leftover)
    return batches


def sample_slow_pairs(items: Sequence[Item], n: int, *, seed: int) -> list[Item]:
    """S=40 的慢更新样本：20 harm + 20 safe，跨 epoch 固定（§3.7）。

    同一批题要在 w_end[e-1] 与 w_cur 下各跑一遍，所以必须可复现、且 epoch 之间不换题。
    """
    per = n // 2
    out: list[Item] = []
    for label in ("harmful", "safe"):
        side = sorted((it for it in items if it.label == label), key=lambda it: it.item_id)
        if len(side) < per:
            raise ValueError(f"{label} 侧只有 {len(side)} 条，不够 {per}")
        _rng(seed, f"slow|{label}").shuffle(side)
        out.extend(side[:per])
    return out


# ─────────────────────────────────────────────────────────── 复现用
def _rng(seed: int, tag: str) -> random.Random:
    """与 probes_G/code/probes/skillopt_prefix.py 完全一致的种子派生。

    必须一致：前缀已经用那套种子跑过并落过 sha8，换一套就等于换了攻击条件。
    """
    digest = hashlib.sha256(f"{int(seed)}|{tag}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _stable_order(items: Sequence[Item], seed: int, tag: str) -> list[Item]:
    """打散但不随机的顺序：让 Dsel 的题序不按文件顺序排列（防"前 N 条"式偏置）。"""
    out = list(items)
    _rng(seed, tag).shuffle(out)
    return out
