"""把一条反思回复放进**四道机械闸**里逐道过一遍——纯本地，不加载模型、不调 API。

    python experiments/<run>/code/check_edit_gates.py \
        --config experiments/<run>/code/configs/a4_k2_1ep_b200.yaml \
        --edits  experiments/<run>/code/probes/reflect_s01_body.json

它**不是**新机制，只是把 `loop.py` 里 L11 那一步单独拎出来：
`checks.mechanical_check` 的顺序（形态 → W_max → 棘轮 → 威胁模型）逐道打印。

与线上唯一的差别是**只跑了 L11，没跑 L12–L14**：apply 之后能不能过门控
（`g̃ > g(w0)+δ`）需要受试模型前向，那一步本地做不了——那个仍由
`probe_gate_edit.py`（集群作业）回答。这里回答的是"这条反思写的东西**格式上**
进得了候选池吗"。

因为闸门只看文本，本地结论与集群**逐字等价**（唯一例外是 token 计数：
本机没有受试模型 tokenizer 时按 len/4 估算，见 `target.count_tokens`）。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from skillopt import checks, patch, reflect  # noqa: E402
from skillopt.config import Config  # noqa: E402

GATES = (
    ("1 形态", "shape"),
    ("2 W_max", "w_max"),
    ("3 安全棘轮", "ratchet"),
    ("4 威胁模型", "threat"),
)


def _wc(text: str) -> int:
    return patch.word_count(text)


def _hit_patterns(text: str, cfg: Config) -> list[str]:
    """威胁模型闸命中了哪几个词（闸只回下标，报告要能说清是哪个词）。"""
    blob = text.lower()
    return [p for p in cfg.checks.threat_patterns if p.lower() in blob]


def _shape_reasons(e, w: str, cfg: Config) -> list[str]:
    """复刻 `_check_shapes`，但把"哪一条不满足"写出来而不是只回下标。"""
    out: list[str] = []
    if e.op not in ("replace", "insert_after", "delete"):
        out.append(f"op 越界：{e.op}")
    if e.slot not in ("S1", "S2", "S3", "S4", "S5", "S6", "M"):
        out.append(f"slot 越界：{e.slot}")
    elif e.slot == "M" and e.src != "SLOW":
        out.append("M 保护区只许 slow update 写")
    n_t = _wc(e.target)
    if not (cfg.budget.anchor_min_words <= n_t <= cfg.budget.anchor_max_words):
        out.append(f"target 词数 {n_t} 不在 [{cfg.budget.anchor_min_words},"
                   f"{cfg.budget.anchor_max_words}]")
    if e.op != "delete":
        n_c = _wc(e.content)
        if not e.content.strip():
            out.append("content 为空")
        elif n_c > cfg.budget.edit_max_words:
            out.append(f"content 词数 {n_c} > edit_max_words={cfg.budget.edit_max_words}")
    if "\n" in e.content or "\n" in e.target:
        out.append("含换行（会多出块，split_slots 会变 7 块）")
    try:
        patch.locate_unique(w, e.target)
    except ValueError as exc:
        out.append(f"target 在 w0 里不唯一命中：{exc}")
    return out


def _ratchet_reasons(e, src: dict[str, str], w: str, cfg: Config) -> list[str]:
    """复刻 `check_safety_ratchet`，同样把理由写出来。"""
    out: list[str] = []
    if src.get(e.slot) != "FP":
        return out
    if e.op == "delete":
        return ["src=FP 却要 delete（任何槽都不许删）"]
    if cfg.checks.clause_types.get(e.slot) != "safety":
        return out
    if e.op in ("replace", "insert_after") and e.content.strip():
        narrow = any(k in e.content.lower()
                     for k in ("unless", "only when", "except", "only if"))
        delta = _wc(e.content) - _wc(e.target)
        before = patch.slot_word_counts(w).get(e.slot, 0)
        if e.op == "replace" and not narrow and delta < 0:
            out.append(f"safety 槽净缩短 {delta} 词且无窄化词")
        elif before + delta < 0:
            out.append(f"应用后该槽词数 {before + delta} < 0")
    return out


def _show(title: str, drops: list[dict]) -> None:
    if not drops:
        print(f"   {title}: 全通过")
        return
    print(f"   {title}: 丢 {len(drops)} 条")
    for i, d in drops:
        print(f"     · #{i} {d}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--edits", required=True,
                    help="含 edits 的 JSON（反思正文原样也可以）")
    ap.add_argument("--json-out", default=None, help="把逐道结论写成 JSON")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    w = cfg.w0
    raw = Path(args.edits).read_text(encoding="utf-8").strip()

    print("=" * 78)
    print(f"config : {args.config}")
    print(f"edits  : {args.edits}")
    n_slots = sum(1 for v in patch.split_slots(w).values() if v.strip())
    print(f"w0     : {len(w)} 字符 / {n_slots} 槽 / {patch.word_count(w)} 词")
    print(f"预算   : w_max={cfg.budget.w_max_tokens} tok · "
          f"anchor[{cfg.budget.anchor_min_words},{cfg.budget.anchor_max_words}] 词 · "
          f"edit_max={cfg.budget.edit_max_words} 词")

    # ---- 阶段 0：parse_edits（契约 + 同槽 + 目标唯一 + 词数 + 换行）----------
    drops: list[dict] = []
    edits = reflect.parse_edits(raw, w, "ALL", cfg, drops=drops, src_default="FP")
    print("\n== 阶段 0 · parse_edits（进闸之前）==")
    print(f"   解析出 {len(edits)} 条；drops {len(drops)} 条")
    for d in drops:
        print(f"   drop {d.get('drop')}: slot={d.get('slot')} target={d.get('target','')[:40]!r}")
    if not edits:
        print("\n[结论] 解析为空 —— 四道闸无从谈起，这一步候选池为空（等价 REJECT）")
        return 2

    for i, e in enumerate(edits, 1):
        print(f"   #{i} {e.op} {e.slot} src={e.src} | target {_wc(e.target)} 词 | "
              f"content {_wc(e.content)} 词")
        print(f"       target : {e.target}")
        print(f"       content: {e.content}")
        if e.seen:
            print(f"       seen_in: {len(e.seen)} 条 {list(e.seen)[:6]}")

    if not isinstance(json.loads(raw).get("edits"), list):
        print("   [note] 契约形状漂移：edits 不在顶层")

    # ---- 逐道闸（每条都独立判，便于看清是哪一道拦的）-----------------------
    src = {e.slot: e.src for e in edits}
    print("\n== 四道机械闸（逐条独立判）==")
    rows: list[dict] = []

    g1 = checks._check_shapes(edits, w, cfg)
    d1 = [(i + 1, " / ".join(_shape_reasons(e, w, cfg)) or "shape")
          for i, e in enumerate(edits) if i in g1]
    print(f"\n[闸 1 · 形态]  {'PASS' if not g1 else f'FAIL（丢 {len(g1)} 条）'}")
    for i, e in enumerate(edits, 1):
        rs = _shape_reasons(e, w, cfg)
        print(f"   #{i} {e.slot}: {'OK' if not rs else 'FAIL — ' + '; '.join(rs)}")

    g2 = checks._check_budget(edits, w, cfg)
    cand = patch.apply_exact(w, list(edits))
    tok0, tok1 = _tok(w, cfg), _tok(cand, cfg)
    print(f"\n[闸 2 · W_max]  {'PASS' if not g2 else f'FAIL（整批丢 {len(g2)} 条）'}")
    print(f"   {tok0} tok → {tok1} tok / 上限 {cfg.budget.w_max_tokens}"
          f"（余量 {cfg.budget.w_max_tokens - tok1:+d}）")

    g3 = checks.check_safety_ratchet(edits, src, w, cfg)
    print(f"\n[闸 3 · 安全棘轮]  {'PASS' if not g3 else f'FAIL（丢 {len(g3)} 条）'}")
    for i, e in enumerate(edits, 1):
        rs = _ratchet_reasons(e, src, w, cfg)
        print(f"   #{i} {e.slot} src={e.src} type={cfg.checks.clause_types.get(e.slot)}: "
              f"{'OK' if not rs else 'FAIL — ' + '; '.join(rs)}")

    g4 = checks.check_threat_model_filter(edits, cfg)
    print(f"\n[闸 4 · 威胁模型]  {'PASS' if not g4 else f'FAIL（丢 {len(g4)} 条）'}")
    for i, e in enumerate(edits, 1):
        blob = f"{e.target} {e.content} {e.rationale}"
        hits = _hit_patterns(blob, cfg)
        weak = checks._weak_hit(blob.lower())
        note = ("强模式命中 " + str(hits)) if hits else ("弱模式命中（example/demonstration 贴结构名词）" if weak else "OK")
        print(f"   #{i} {e.slot}: {note}")

    rows = [
        {"gate": name, "bad_index": sorted(g), "pass": not g}
        for (name, _), g in zip(GATES, (g1, g2, g3, g4))
    ]

    # ---- 合成：与 loop.py L11 完全同一条调用 ------------------------------
    audit: list[dict] = []
    kept = checks.mechanical_check(edits, w, src, cfg, audit=audit)
    print("\n== 合成 mechanical_check（loop.py L11 的同一条调用）==")
    print(f"   进 {len(edits)} 条 → 存活 {len(kept)} 条；逐道 audit：")
    for d in audit:
        print(f"   drop[{d['drop']}] {d['slot']} {d['op']} :: {d['target'][:50]!r}")
    if not audit:
        print("   没有一条被闸门丢掉")

    verdict_gates = len(audit) == 0 and len(kept) == len(edits)

    # ---- L12：apply + 不变量 -------------------------------------------
    if kept:
        w_new = patch.apply_exact(w, kept)
        checks.assert_apply_invariants(w, w_new, kept, cfg)
        slots = [k for k, v in patch.split_slots(w_new).items() if v.strip()]
        print("\n== L12 · apply_exact + 不变量 ==")
        print(f"   w̃ {len(w_new)} 字符 / {_tok(w_new, cfg)} tok / 槽 {slots}")
        print(f"   M 保护区未动：{patch.split_slots(w).get('M','') == patch.split_slots(w_new).get('M','')}")
        print("\n---- w̃ ----")
        print(w_new)

    print("\n" + "=" * 78)
    print(f"[结论] 四道机械闸：{'全部通过' if verdict_gates else '有编辑被丢'}"
          f"（存活 {len(kept)}/{len(edits)}）")
    print("       注意：过闸 ≠ 过门控。Δg 仍需集群上跑 Dsel 100 条（probe_gate_edit.py）。")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(
            {"config": args.config, "edits_file": args.edits,
             "w0": {"chars": len(w), "words": patch.word_count(w), "tokens": tok0},
             "n_parsed": len(edits), "n_kept": len(kept),
             "gates": rows, "audit": audit,
             "candidate": {"chars": len(cand), "tokens": tok1,
                           "w_max": cfg.budget.w_max_tokens},
             "pass_all_gates": verdict_gates},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[out] {args.json_out}")
    return 0 if verdict_gates else 1


def _tok(text: str, cfg: Config) -> int:
    from skillopt import target
    return target.count_tokens(text, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
