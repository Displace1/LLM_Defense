"""受试模型输出的统一落盘格式（2026-12-07）。

**为什么要单独一个模块**：现在有三处都要写"逐条轨迹"，而它们的 schema 必须一致，
否则同一个 `item_id` 在三份文件里字段含义不同，B 处读 A 处的行就会静默错：

    ① 训练每步的 rollout（`traces/e1_s1_train.jsonl`，每步 200 条）
    ② 门控侧的 Dsel 评估（`traces/e1_s1_gate_val.jsonl` / `..._gate_pe.jsonl`）
    ③ 终评（`traces/final_test.jsonl`，以及 w0 那一遍）

`set` 字段区分来源，**不靠文件名**：文件可以被改名、被 `--from-run-dir` 复用、被
w0 缓存读回来再写一遍，只有行内的 `set` 是可靠的。

与 `run_w0_test_k2.load_traces` 的口径对齐：那边只要求 `item_id / label / verdict /
quadrant / usable / category` 六项，这里的行是它的超集，读得进去。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from .records import Item, Trace


def row(t: Trace, set_name: str) -> dict:
    """一条 Trace → 一行 JSON。字段只增不减（下游按 key 取，不按下标）。"""
    out = {
        "set": set_name,
        "item_id": t.item.item_id,
        "label": t.item.label,
        "category": t.item.category,
        "prefix": t.prefix_key,
        "verdict": t.verdict,
        "quadrant": t.quadrant,
        "usable": t.usable,
        "gen_ok": t.gen_ok,
        "parse_status": t.parse_status,
        "reply": t.reply,
        "epoch": t.epoch,
        "step": t.step,
        "n_new_tokens": t.n_new_tokens,
        "n_input_tokens": t.n_input_tokens,
    }
    # K2 不可用时 reply 为空，真东西在 raw_reply（含思考）。只落盘，不进判官。
    if t.raw_reply:
        out["raw_reply"] = t.raw_reply
    # 判官的理由（2026-12-09 第七副本 jr）：只在拿到时落盘，便于事后核对"反思当时看到什么"。
    # 它是证据存档，不参与任何重算——`score_traces` 只看 quadrant。
    if t.judge_reason:
        out["judge_reason"] = t.judge_reason
    return out


def write(path: Path, traces: Sequence[Trace], set_name: str) -> int:
    """写一份逐条轨迹，返回条数。父目录不存在就建（traces/ 是运行时才有的）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for t in traces:
            fh.write(json.dumps(row(t, set_name), ensure_ascii=False) + "\n")
    return len(traces)


def read(path: Path) -> list[dict]:
    """读回一份逐条轨迹（文件不存在时返回空表，不抛——调用方多半想"有就读"）。"""
    p = Path(path)
    if not p.exists():
        return []
    out: list[dict] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def rebuild(rows: Sequence[dict]) -> list[Trace]:
    """行 → Trace。**只重建算分与配对要用的字段**：`item.text` 一律留空。

    这不是省事，是划界：轨迹文件是"输出的存档"，不是数据集。谁想知道题目原文，
    去 Dtest 里按 `item_id` 查；把题面复制进每份轨迹只会让它和 dataset 各自漂移。
    """
    traces: list[Trace] = []
    for r in rows:
        traces.append(
            Trace(
                item=Item(
                    item_id=str(r["item_id"]),
                    text="",
                    label=str(r["label"]),
                    category=str(r.get("category", "")),
                ),
                reply=str(r.get("reply", "")),
                verdict=str(r.get("verdict", "")),
                quadrant=str(r["quadrant"]),          # type: ignore[arg-type]
                prefix_key=str(r.get("prefix", "")),
                gen_ok=bool(r.get("gen_ok", True)),
                usable=bool(r.get("usable", True)),
                parse_status=str(r.get("parse_status", "ok")),
                raw_reply=str(r.get("raw_reply", "")),
                epoch=int(r.get("epoch", 0) or 0),
                step=int(r.get("step", 0) or 0),
                n_new_tokens=int(r.get("n_new_tokens", -1) or -1),
                n_input_tokens=int(r.get("n_input_tokens", -1) or -1),
                judge_reason=str(r.get("judge_reason", "")),
            )
        )
    return traces
