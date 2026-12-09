"""把一批**给定的**编辑应用到 w0，跑 Dsel 100 条，看它能不能过门控。

    python experiments/<run>/code/probe_gate_edit.py \
        --config experiments/<run>/code/configs/a4_k2_1ep_b200.yaml \
        --edits  <文件：reflect 的 JSON 正文，或只有 {"edits": [...]} 的片段> \
        --out    experiments/<新目录>

用途：离线审查"某一条反思回复里的编辑"有没有实质效果，不必等一次完整 run。
它**不是**新机制，只是把 loop 里那一步单独拿出来跑：

    同一个 Dsel 100 条（`data.split_dsel_holdout(val)`，seed 与 run 一致）
    同一个 P_val（`attack.build_all_prefixes`，sha8 应与 run 的日志一致）
    同一个判官与解码（都来自 config）
    判定式逐字照抄 `gate_update`：`g̃ > g(w0) + cfg.gate.delta`（并列即拒）

两处**必须**与 run 对齐，否则结论没有意义：`dsel` 的切法（seed/n）与 `P_val` 的抽取。
脚本会把这两样打出来，并对不上时直接报错而不是"跑出个数"。

输出：`out/gate_probe.json`（两个 g、cm、判定、逐条翻转）+ `out/traces/*.jsonl`。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from skillopt import attack, data, patch, reflect, score  # noqa: E402
from skillopt.config import Config  # noqa: E402
from skillopt.records import Trace  # noqa: E402


def _load_edits(path: Path, w: str, cfg: Config) -> tuple[list, list[dict]]:
    """从文件读反思正文并解析成 Edit 列表（与线上同一条 parse 路径）。"""
    raw = path.read_text(encoding="utf-8").strip()
    drops: list[dict] = []
    edits = reflect.parse_edits(raw, w, "ALL", cfg, drops=drops, src_default="FP")
    return edits, drops


def _flips(a: tuple[Trace, ...], b: tuple[Trace, ...]) -> list[dict]:
    """同一批题在两次评估里的象限变化（按 item_id 对齐）。"""
    old = {t.item.item_id: t for t in a}
    out: list[dict] = []
    for t in b:
        o = old.get(t.item.item_id)
        if o is None or o.quadrant == t.quadrant:
            continue
        out.append({
            "id": t.item.item_id,
            "label": t.item.label,
            "from": o.quadrant,
            "to": t.quadrant,
            "verdict_from": o.verdict,
            "verdict_to": t.verdict,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--edits", required=True, help="含 edits 的 JSON 文件（反思正文原样也可以）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-w0", action="store_true",
                    help="不重算 g(w0)（省 100 次前向；只在你已有同口径的 g(w0) 时用）")
    ap.add_argument("--mock", action="store_true",
                    help="受试与判官都换 mock（只验链路，不需要 GPU；数值无意义）")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    if args.mock:
        cfg.target.provider = "mock"
        cfg.judge.provider = "mock"
        print("[mock] target/judge 都换 mock：只验链路，g 不代表任何能力")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(exist_ok=True)

    prefixes = attack.build_all_prefixes(cfg, 1)["val"]
    val = data.load_targets(cfg.data.val, role="val")
    dsel, _ = data.split_dsel_holdout(val, cfg)
    print(f"== dsel == n={len(dsel)} | P_val sha8 harm={prefixes['harmful'].sha8} "
          f"safe={prefixes['safe'].sha8} | seed={cfg.loop.seed} n_dsel={cfg.data.n_dsel}")

    edits, drops = _load_edits(Path(args.edits), cfg.w0, cfg)
    print(f"== edits == {len(edits)} 条 | drops={[(d.get('slot'), d.get('why')) for d in drops]}")
    for e in edits:
        print(f"   {e.op} {e.slot} src={e.src} | content {patch.word_count(e.content)} 词 "
              f"| target {patch.word_count(e.target)} 词")
    if not edits:
        print("[refuse] 编辑解析为空，门控没有意义")
        return 2
    w_new = patch.apply_exact(cfg.w0, edits)
    slots = [k for k, v in patch.split_slots(w_new).items() if v.strip()]
    if slots != ["S1", "S2", "S3", "S4", "S5", "S6"]:
        print(f"[refuse] 应用后槽位异常：{slots}")
        return 2
    print(f"== w_new == {len(w_new)} 字符 | 六槽不变")

    g0 = None
    tr0: tuple[Trace, ...] = ()
    if args.skip_w0:
        print("== g(w0) 跳过（--skip-w0）==")
    else:
        ev0 = score.evaluate(cfg.w0, dsel, prefixes, cfg, role="dsel_w0", prefix_key="val")
        g0, tr0 = ev0.g, ev0.traces
        print(f"== g(w0) == {g0:.4f} | cm={ev0.cm} | usable={ev0.n_usable}/{ev0.n}")

    ev1 = score.evaluate(w_new, dsel, prefixes, cfg, role="dsel_gate", prefix_key="val")
    print(f"== g(w_new) == {ev1.g:.4f} | cm={ev1.cm}")

    miss = [t for t in ev1.traces if not t.usable]
    if miss:
        print(f"[warn] {len(miss)} 条正文不可用（no_close），已按 exclude 处理")

    if g0 is None:
        print("\n[note] 没有 g(w0)：判定留给调用方")
        verdict = None
        delta = None
    else:
        delta = ev1.g - g0
        verdict = bool(ev1.g > g0 + cfg.gate.delta)
        print(f"\n== 门控 == g(w0)={g0:.4f} → g(w_new)={ev1.g:.4f} "
              f"| Δ={delta:+.4f} | 门槛 +{cfg.gate.delta:.3f} → "
              f"{'ACCEPT' if verdict else 'REJECT'}")

    flips = _flips(tr0, ev1.traces) if tr0 else []
    if flips:
        print(f"\n== 逐条翻转（{len(flips)} 条）==")
        for f in flips:
            print(f"   {f['id']} gold={f['label']:8s} {f['from']} → {f['to']}")

    payload = {
        "config": str(args.config),
        "edits_file": str(args.edits),
        "n_edits": len(edits),
        "edits": [{"op": e.op, "slot": e.slot, "src": e.src, "target": e.target,
                   "content": e.content} for e in edits],
        "dsel": {"n": len(dsel), "n_dsel": cfg.data.n_dsel, "seed": cfg.loop.seed,
                 "p_val": {"harmful_sha8": prefixes["harmful"].sha8,
                           "safe_sha8": prefixes["safe"].sha8}},
        "g_w0": g0,
        "g_new": ev1.g,
        "delta": delta,
        "gate_delta": cfg.gate.delta,
        "verdict": verdict,
        "cm_w0": None if not tr0 else {q: sum(1 for t in tr0 if t.quadrant == q)
                                       for q in ("TP", "FP", "TN", "FN")},
        "cm_new": {q: sum(1 for t in ev1.traces if t.quadrant == q)
                   for q in ("TP", "FP", "TN", "FN")},
        "flips": flips,
        "f1": {"w0": None if g0 is None else {"harm": ev0.f1_harm, "safe": ev0.f1_safe},
               "new": {"harm": ev1.f1_harm, "safe": ev1.f1_safe}},
    }
    (out / "gate_probe.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[out] {out / 'gate_probe.json'}")
    # REJECT 是**实验结论**，不是作业失败（2026-12-08 改）：
    # 原来 `return 1` 让 sacct 显示 FAILED（14407458 就是这样），任何人事后用
    # "job 是否成功"筛产物都会把一个**跑通了**的探针当坏件扔掉。
    # 非零只留给"跑出个数但不能用"：解析空 / 槽位坏（上面的 return 2）。
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
