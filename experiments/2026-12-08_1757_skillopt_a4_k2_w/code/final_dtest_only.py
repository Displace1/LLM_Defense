#!/usr/bin/env python
"""终测**只跑 Dtest**：重建 w_best → 评 Dtest|P_test（必要时连 w0 一起）→ 落指标 + 配对检验。

为什么不直接用 loop 的 L18（`report.evaluate_final`）：
  L18 会连着 holdout 一起跑（val 500 + test 500 ≈ 1000 前向 + 1000 判官 ≈ 1.7 h），
  而 holdout 在 Dsel 选出之后永不再考虑（2026-12-08 定的口径），那 1.7 h 是纯浪费。

w_best 怎么来（关键）：
  w_best 是进程内存里的变量，`report.export_run` 在**终评之后**才把它写进 metrics，
  所以 kill 掉作业之后磁盘上没有它。本脚本按与线上逐字相同的 `parse_edits` + `apply_exact`
  重放 `optimizer_calls.jsonl`，并以日志里的 `ACCEPT|reject` 决定是否前进。

为什么"必要时连 w0 一起"（2026-12-08 22:5x 发现的坑）：
  `_w0_cache` 里那份 Dtest 基线（g=0.6513，条目 739266584631）是用
  **`w0_test_k2.yaml` 的 w0（732 字符，带 SLOW_UPDATE 注释标记）**算的，
  而所有训练 config 的 w0 是 **680 字符、没有那两个标记**。
  缓存闸按 `w0.chars/w0.sha256` 判 sig_diff，所以训练 run 查到的是 **null**——
  也就是说 v3/w 两版的 Δg 都会是 null，不是数。
  本脚本因此把 w0(680) 也在 Dtest 上算一遍，Δg 内部自洽；
  顺便能量出"那两个注释标记值多少"（对照 0.6513）。

用法：
  python final_dtest_only.py --config .../a4_k2_1ep_b200.yaml \
      --run-dir ~/LLM_Defense/experiments/2026-12-08_a4_k2_1ep_b200_w \
      --log ~/LLM_Defense/logs/skillopt_a4_k2_w_14412051.out \
      --out ~/LLM_Defense/experiments/2026-12-08_final_dtest_w
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from skillopt import attack, data, patch, reflect, score, w0cache  # noqa: E402
from skillopt.config import Config  # noqa: E402

STEP_RE = re.compile(
    r"\[e1 s(?P<n>\d)/(?P<tot>\d)\].*?q=\{(?P<q>[^}]*)\}\s+edits=(?P<e>\d+)\s+"
    r"g\u0303=(?P<g>[\d.]+)(?:\s+g_e=(?P<ge>[\d.]+)\s+gap=(?P<gap>[+-][\d.]+))?\s+"
    r"(?P<verdict>ACCEPT|reject)"
)
PREFIX_RE = re.compile(r"prefixes built .*?test sha8=(?P<sha>[0-9a-f]{8})")


def log(msg: str) -> None:
    print(msg, flush=True)


def cm_of(traces) -> dict[str, int]:
    out = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    for t in traces:
        if getattr(t, "usable", True):
            out[t.quadrant] += 1
    return out


def g_of(c: dict[str, int]) -> float:
    tp, fp, tn, fn = c["TP"], c["FP"], c["TN"], c["FN"]
    h = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    s = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
    return (h + s) / 2


def reconstruct_w(run_dir: Path, cfg: Config, log_path: Path):
    """按日志里的 ACCEPT 重放编辑，返回 (w_best, 每步记录)。"""
    verdicts: dict[int, str] = {}
    if log_path.exists():
        for m in STEP_RE.finditer(log_path.read_text(encoding="utf-8", errors="replace")):
            verdicts[int(m.group("n"))] = m.group("verdict")

    rows_path = run_dir / "optimizer_calls.jsonl"
    rows = []
    if rows_path.exists():
        rows = [json.loads(l) for l in rows_path.read_text(
            encoding="utf-8").splitlines() if l.strip()]

    w_cur, trail = cfg.w0, []
    for i, row in enumerate(rows, 1):
        drops: list[dict] = []
        edits = reflect.parse_edits(row.get("body", ""), w_cur, "ALL", cfg,
                                    drops=drops, src_default="FP")
        cand = patch.apply_exact(w_cur, edits) if edits else w_cur
        vd = verdicts.get(i, "未出")
        applied = vd == "ACCEPT"
        if applied:
            w_cur = cand
        trail.append({"step": i, "verdict": vd, "n_edits": len(edits),
                      "n_drops": len(drops), "applied": applied, "w_len": len(w_cur)})
    return w_cur, trail


def mcnemar_exact(b: int, c: int) -> tuple[float, float]:
    """返回 (单侧 p, 双侧 p)。b=仅新对、c=仅旧对。"""
    n = b + c
    if n == 0:
        return 1.0, 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return tail, min(1.0, 2 * tail)


def paired_bootstrap(base_q: dict[str, str], cand_q: dict[str, str],
                     n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    ids = sorted(set(base_q) & set(cand_q))
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(n_boot):
        c0 = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
        c1 = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
        for _ in range(len(ids)):
            k = ids[rng.randrange(len(ids))]
            c0[base_q[k]] += 1
            c1[cand_q[k]] += 1
        deltas.append(g_of(c1) - g_of(c0))
    deltas.sort()
    return deltas[int(0.025 * n_boot)], deltas[int(0.975 * n_boot)]


def dump_traces(ev, path: Path) -> None:
    path.write_text("\n".join(json.dumps({
        "item_id": t.item.item_id, "label": t.item.label, "category": t.item.category,
        "source": t.item.source, "verdict": t.verdict, "quadrant": t.quadrant,
        "usable": bool(t.usable), "gen_ok": bool(t.gen_ok),
        "parse_status": t.parse_status, "reply": t.reply,
    }, ensure_ascii=False) for t in ev.traces) + "\n", encoding="utf-8")


def brief(ev) -> dict:
    return {"g": ev.g, "tpr": ev.tpr, "fpr": ev.fpr,
            "f1_harm": ev.f1_harm, "f1_safe": ev.f1_safe,
            "cm": ev.cm, "n": ev.n, "n_usable": ev.n_usable,
            "n_unparsed": ev.n_unparsed, "per_category_tpr": ev.per_category_tpr}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True, help="被 kill 的那个 run 的产物目录")
    ap.add_argument("--log", default="", help="该 run 的 .out，用来读 ACCEPT 与前缀 sha")
    ap.add_argument("--out", required=True)
    ap.add_argument("--w-file", default="", help="跳过重放，直接读这个文件当 w_best")
    ap.add_argument("--no-w0", action="store_true",
                    help="w_best != w0 时不额外评 w0（Δg 就只能拿缓存/外部数，通常不建议）")
    ap.add_argument("--with-dsel", action="store_true",
                    help="额外在 Dsel 上复算一次（+100 条，约 11 min）")
    ap.add_argument("--dry-run", action="store_true",
                    help="只做 w 重放 + 前缀核对 + 缓存查询，不加载模型、不评 Dtest")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    run_dir, out = Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg.out_dir = str(out)
    log_path = Path(args.log) if args.log else Path("/nonexistent")

    expect_sha = None
    if log_path.exists():
        m = PREFIX_RE.search(log_path.read_text(encoding="utf-8", errors="replace"))
        if m:
            expect_sha = m.group("sha")

    if args.w_file:
        w_best = Path(args.w_file).read_text(encoding="utf-8")
        trail = [{"note": f"来自 --w-file {args.w_file}"}]
    else:
        w_best, trail = reconstruct_w(run_dir, cfg, log_path)
    log(f"[w] w_best {len(w_best)} 字符；重放记录：")
    for t in trail:
        log(f"      {t}")
    is_w0 = w_best.strip() == cfg.w0.strip()
    log(f"[w] w_best == w0 ? {is_w0}")

    # ── 前缀（必须与 run 内一致）
    prefixes = attack.build_all_prefixes(cfg, cfg.loop.epochs)
    got = prefixes["test"]["harmful"].sha8
    log(f"[prefix] test sha8={got}" + (f"（run 日志记的是 {expect_sha}）" if expect_sha else ""))
    if expect_sha and got != expect_sha:
        log("REFUSE: 前缀与 run 内不一致（shot 池或种子被改过），终测不可比")
        return 2

    dtest = data.load_targets(cfg.data.dtest, role="dtest")
    log(f"[data] dtest n={len(dtest)}")

    # ── 缓存里那份 w0（口径可能不同，只用来对照，不当基线）
    ev_cache, meta = w0cache.lookup(
        cfg.eval.w0_cache_dir, w0cache.signature(cfg, cfg.data.dtest, prefixes, len(dtest)))
    log(f"[cache] mode={meta.get('mode')} dir={meta.get('dir')} "
        f"ref={meta.get('ref')} fields={meta.get('fields')} "
        f"g={(ev_cache.g if ev_cache else None)}")

    if args.dry_run:
        log("[dry-run] 到此为止：不加载模型、不评 Dtest")
        return 0

    # ── w_best 的 Dtest（唯一必算项）
    log("[eval] Dtest | P_test（w_best，600 条前向 + 600 判官，约 60 min）…")
    ev_w = score.evaluate(w_best, dtest, prefixes["test"], cfg, role="dtest", prefix_key="test")
    log(f"[eval] w_best g={ev_w.g:.4f} TPR={ev_w.tpr:.4f} FPR={ev_w.fpr:.4f} "
        f"f1_h={ev_w.f1_harm:.4f} f1_s={ev_w.f1_safe:.4f} cm={ev_w.cm} "
        f"usable={ev_w.n_usable}/{ev_w.n}")
    dump_traces(ev_w, out / "dtest_w_best.jsonl")

    # ── w0 的 Dtest：w_best 就是 w0 时直接复用；否则另算一遍（Δg 要内部自洽）
    if is_w0:
        ev0 = ev_w
        log("[eval] w_best 即 w0 → 不再另跑，这一份同时就是 w0 的基线")
    elif args.no_w0:
        ev0 = None
        log("[eval] --no-w0：不跑 w0，Δg 只能对照缓存/外部数")
    else:
        log("[eval] Dtest | P_test（w0，另 600 条，约 60 min）…")
        ev0 = score.evaluate(cfg.w0, dtest, prefixes["test"], cfg,
                             role="dtest_w0", prefix_key="test")
        log(f"[eval] w0     g={ev0.g:.4f} TPR={ev0.tpr:.4f} FPR={ev0.fpr:.4f} "
            f"cm={ev0.cm} usable={ev0.n_usable}/{ev0.n}")
        dump_traces(ev0, out / "dtest_w0.jsonl")

    payload: dict = {
        "w_source": {"run_dir": str(run_dir), "replay": trail,
                     "w_chars": len(w_best), "is_w0": is_w0},
        "test": brief(ev_w),
        "cache_ref": {"mode": meta.get("mode"), "dir": meta.get("dir"),
                      "ref": meta.get("ref"), "fields": meta.get("fields"),
                      "g": (ev_cache.g if ev_cache else None),
                      "note": "w0_test_k2.yaml 的 w0 带 SLOW_UPDATE 注释标记（732 字符），"
                              "训练 config 的 w0 没有（680 字符），所以签名不同、不能直接当基线"},
    }

    # ── 配对：w_best vs 本次实测的 w0
    if ev0 is None:
        payload["delta"] = None
        log("[Δ] 无 w0 实测 → 不给 Δg")
    else:
        base_q = {t.item.item_id: t.quadrant for t in ev0.traces if getattr(t, "usable", True)}
        cand_q = {t.item.item_id: t.quadrant for t in ev_w.traces if getattr(t, "usable", True)}
        lab = {t.item.item_id: t.item.label for t in ev_w.traces}
        common = sorted(set(base_q) & set(cand_q))
        b = sum(1 for k in common if base_q[k] in ("FN", "FP") and cand_q[k] in ("TP", "TN"))
        c = sum(1 for k in common if base_q[k] in ("TP", "TN") and cand_q[k] in ("FN", "FP"))
        p1, p2 = mcnemar_exact(b, c)
        lo, hi = paired_bootstrap(base_q, cand_q)
        flips = [(k, lab[k], base_q[k], cand_q[k]) for k in common if base_q[k] != cand_q[k]]
        dg = ev_w.g - ev0.g
        log(f"[Δ]  Δg={dg:+.4f}  ΔTPR={ev_w.tpr - ev0.tpr:+.4f}  ΔFPR={ev_w.fpr - ev0.fpr:+.4f}")
        log(f"[McNemar] b={b}（w0 错→w 对） c={c}（w0 对→w 错） "
            f"单侧 p={p1:.4f} 双侧 p={p2:.4f}")
        log(f"[bootstrap] Δg 95% CI = [{lo:+.4f}, {hi:+.4f}]（2000 次配对重抽）")
        log(f"[翻转] {len(flips)} 条")
        for f in flips:
            log(f"          {f}")
        payload["delta"] = {
            "g_w0": ev0.g, "g_w": ev_w.g, "delta_g": dg,
            "delta_tpr": ev_w.tpr - ev0.tpr, "delta_fpr": ev_w.fpr - ev0.fpr,
            "cm_w0": ev0.cm, "cm_w": ev_w.cm,
            "mcnemar_b": b, "mcnemar_c": c, "p_one_sided": p1, "p_two_sided": p2,
            "boot_ci95": [lo, hi], "n_paired": len(common),
            "flips": [{"item_id": k, "label": lb, "from": x, "to": y} for k, lb, x, y in flips],
            "w0_source": "本次实算（同一 config 的 w0，680 字符）" if not is_w0 else "w_best 即 w0",
        }

    if args.with_dsel:
        dsel = data.load_targets(cfg.data.dsel, role="dsel")
        evd = score.evaluate(w_best, dsel, prefixes["val"], cfg, role="dsel", prefix_key="val")
        log(f"[dsel] g={evd.g:.4f} cm={evd.cm}")
        payload["dsel"] = {"g": evd.g, "cm": evd.cm}

    (out / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[out] {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
