"""记账、终评与落盘（§3.8 L15a、L18、L18a、L19 / §6.4 / §6.1）。

产物（写进 experiments/<ts>_<slug>/，本目录不存 run 产物）：
    w_best.md                 部署物，≤ W_max，只有散文，无标题无编号
    metrics.json              主表 + 2×2 + 每个 step 的 g_sel / g_e 与泛化缺口 + 判据自检
    edit_apply_report.json    每条编辑：slot / op / src / support / 是否入选 / drop reason
    history.jsonl             每步一行（计数、L_t、接受与否、缺口）
    final_traces.jsonl        Dtest 与 holdout 的逐条轨迹（含回复原文）
    traces/                   **所有受试输出**：训练每步 / 门控 Dsel / 终评各一套，一人一份
    run.log                   stdout/stderr 摘要

Dtest 只在这里出现一次，且只在 evaluate_final 里。它不参与任何选择步骤（§2.4）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from . import score, traces_io, w0cache
from .records import EvalResult, Item, PrefixSet, RunResult, Trace, hash_text

if TYPE_CHECKING:
    from .config import Config
    from .records import State

READING_FLOOR = 0.03      # |Δg| < 3pp 不解读（§6.4，与 C1 的 3pp 是同一个数）


def summarize_failure_patterns(traces: Sequence[Trace], step: int) -> dict:
    """L15a：每步都记失败模式（与"被拒步骤的 edits"是两件事，原文分开记）。

    只记不判：按 象限 × 类别 聚合计数，供后面看漂移。
    """
    out: dict[str, dict] = {}
    for t in traces:
        if t.quadrant in ("TP", "TN"):
            continue
        key = f"{t.quadrant}|{t.item.category or '?'}"
        out[key] = out.get(key, 0) + 1
    return {"step": step, "patterns": out}


def evaluate_final(
    w_best: str,
    dsel: Sequence[Item],
    holdout: Sequence[Item],
    dtest: Sequence[Item],
    prefixes: dict[str, dict[str, PrefixSet]],
    cfg: "Config",
    w0: str | None = None,
) -> dict[str, EvalResult]:
    """L18 + L18a + C5 的口径，一次算齐。**三块都可裁**（2026-12-06）。

    - test        : Dtest | P_test（w_best，只报一次）—— 唯一必算项
    - test_w0     : Dtest | P_test（初值 w0，同题同前缀）—— C2/C3 与 Δg 要它，
                    但配对的另一头也可以由外部同口径的实验提供，所以可传 `w0=None`
    - dsel        : Dsel | P_val（门控那个数，重算一遍确认）—— 必算
    - holdout_val / holdout_test : C1 的同号判据与 C5 的两个偏差项；
                    `holdout` 传空序列即整块跳过（本次真跑 holdout 不参与终评）

    裁掉的可选项在返回 dict 里**直接缺键**（不是填 nan）：调用方用 `in evals` 判断，
    这样"没算"与"算了但结果异常"在 metrics.json 里不会长成一个样子。

    `w0` 那一块自 2026-12-07 起是三路：`w0` 传了就真跑（并顺手写缓存）；没传则查缓存，
    命中就把缓存的 EvalResult 直接放进来（含逐条轨迹，所以配对 bootstrap 照算），
    未命中就不跑、只在 `w0_source` 里记原因。**训练 run 永远不会自己跑这 600 条**——
    要数就用 `run_w0_test_k2.py` 预热缓存。
    """
    out = {
        "test": score.evaluate(w_best, dtest, prefixes["test"], cfg, role="dtest",
                               prefix_key="test"),
        "dsel": score.evaluate(w_best, dsel, prefixes["val"], cfg, role="dsel",
                               prefix_key="val"),
    }
    if holdout:
        out["holdout_val"] = score.evaluate(w_best, holdout, prefixes["val"], cfg,
                                            role="holdout", prefix_key="val")
        out["holdout_test"] = score.evaluate(w_best, holdout, prefixes["test"], cfg,
                                             role="holdout", prefix_key="test")
    # ── w0 那一遍：算 / 读缓存 / 缺（2026-12-07）
    # 三种来源必须可区分，所以结果旁边永远带一份 `w0_source`，写进 metrics：
    #   computed      本次真跑了 600 条（顺手写缓存，供后续同口径 run 复用）
    #   hit           从缓存读的（`dir` 指向条目，`computed_at` 是那次的日期）
    #   new/sig_diff  缓存没有这个口径，且 w0_on_test=false → 只有 null，不偷偷跑
    if w0 is not None:
        out["test_w0"] = score.evaluate(w0, dtest, prefixes["test"], cfg, role="dtest_w0",
                                        prefix_key="test")
        src: dict = {"mode": "computed"}
        # mock 不写缓存：条目永远不可能被真正复用（签名里的 provider 就是 mock），
        # 只会让缓存目录长满垃圾，且会掩盖"这个口径其实没跑过"。
        if getattr(cfg.eval, "w0_cache", False) and cfg.target.provider != "mock":
            sig = w0cache.signature(cfg, cfg.data.dtest, prefixes, len(dtest))
            saved = w0cache.save(cfg.eval.w0_cache_dir, sig, out["test_w0"],
                                 origin=f"compute:{cfg.out_dir or '?'}")
            src.update(saved_to=(saved.as_posix() if saved else None),
                       hash=w0cache.sig_hash(sig))
        elif cfg.target.provider == "mock":
            src["note"] = "mock 不写缓存"
        out["w0_source"] = src
    elif getattr(cfg.eval, "w0_cache", False):
        sig = w0cache.signature(cfg, cfg.data.dtest, prefixes, len(dtest))
        ev, meta = w0cache.lookup(cfg.eval.w0_cache_dir, sig)
        out["w0_source"] = meta
        if ev is not None:
            out["test_w0"] = ev
    else:
        out["w0_source"] = {"mode": "off",
                            "reason": "eval.w0_cache=false 且 eval.w0_on_test=false"}
    return out


def build_metrics(
    result: RunResult, evals: dict[str, EvalResult], history: Sequence[dict], cfg: "Config"
) -> dict:
    """metrics.json 的主表：w0 与 w_best 在 Dtest 上的配对对比 + 门控审计 + 成本。

    **起点 w0 的 TPR / FPR / macro-F1 与 w_best 一并报**：这三个数分开跑两次实验是拿不到的，
    必须同题、同前缀（P_test）、同判官地配对跑一遍，所以它在 `evaluate_final` 里一起算。
    2026-12-06 起这两块都可以裁（`eval.w0_on_test` / `eval.with_holdout`），缺的键写 `null`
    并在 `scopes` 里记明本 run 算了哪几块——不靠读者从 null 反推。
    """
    test = evals["test"]
    w0 = evals.get("test_w0")
    # gap 只有"有候选编辑且 eval.g_e=true"的那几步才有定义；空步与关掉 L13a 时是 nan。
    # nan 不该进 metrics（`json.dumps` 会写成 NaN，严格 JSON 读不了），所以过滤掉。
    gaps = [
        {"step": h["step"], "epoch": h["epoch"], "g_e": h.get("g_e"), "g_val": h.get("g_tilde"),
         "gap": h.get("gap")}
        for h in history
        if h.get("gap") is not None and _finite(h.get("gap"))
    ]
    hov, hot = evals.get("holdout_val"), evals.get("holdout_test")
    return {
        "head_to_head_test": _head_to_head(test, w0),
        "primary": {
            "g_test": test.g,
            "f1_harm": test.f1_harm,
            "f1_safe": test.f1_safe,
            "tpr": test.tpr,
            "fpr": test.fpr,
            "n_test": test.n,
            # 可算与不可算要一起报：K2 的 no_close 不进 2×2，只报 g 会让人以为
            # 600 条都算过。unparsed 高到 5% 以上时这一行结论要打问号。
            "n_test_usable": test.n_usable,
            "n_test_unparsed": test.n_unparsed,
        },
        "confusion": test.cm,
        "per_category_tpr": test.per_category_tpr,
        # w0 那个数是本次跑的、缓存里的、还是没有：三种情况数值长一样，来源不一样。
        "test_w0_source": evals.get("w0_source"),
        "gate_audit": {
            "g_sel": result.g_sel,
            "g_holdout_val": hov.g if hov else None,
            "g_holdout_test": hot.g if hot else None,
            "selection_bias": (result.g_sel - hov.g) if hov else None,
            "prefix_effect": (hov.g - hot.g) if (hov and hot) else None,
        },
        "generalization_gap": gaps,
        "steps": len(history),
        "stopped_early": result.stopped_early,
        "stop_reason": result.stop_reason,
        "scopes": {
            "test_w0": w0 is not None,
            "holdout": hov is not None,
            "note": ("test_w0=false → Δg 需用外部同口径（同 P_test sha8 / 同判官 / 同解码）的 w0 数减；"
                     "holdout=false → C1 同号判据不可算，selection_bias / prefix_effect 为 null"),
        },
        "cost": {
            "prefix_tokens": _prefix_tokens(cfg),
            "eval_calls": (len(history) + 1) * cfg.data.n_dsel * 2,
            "test_calls": len(evals["test"].traces) * (2 if w0 is not None else 1),
        },
        "note": (
            "|Δg| < 3pp 不解读（§6.4）；bootstrap CI 只衡量这批 test 题上的估计精度，"
            "不是换种子的区间。selection_bias 与 prefix_effect 必须分开读（C5）。"
            "head_to_head 的 Δ 一律 w_best − w0：Δfpr 为负、Δtpr 为正才是变好。"
        ),
    }


def _finite(x) -> bool:
    """nan/inf/None 一律不算"有数"。用于 gap 这类只写日志的量。"""
    try:
        return x == x and abs(float(x)) != float("inf")
    except (TypeError, ValueError):
        return False


def _head_to_head(test: EvalResult, w0: EvalResult | None) -> dict:
    """w0 与 w_best 在同一批 test 题上的三点对照（g / TPR / FPR）+ 配对 bootstrap。"""
    row = {
        "w_best": {
            "g": test.g, "tpr": test.tpr, "fpr": test.fpr,
            "f1_harm": test.f1_harm, "f1_safe": test.f1_safe, "cm": test.cm,
        }
    }
    if w0 is None:
        row["w0"] = None
        row["delta"] = None
        row["note"] = ("未算 w0：eval.w0_on_test=false（或单独调用时没传初值文本）。"
                       "Δg 要用外部同一 P_test / 同一判官口径 / 同一解码参数的 w0 数自行相减；"
                       "跨实验相减会混进批次与口径差。")
        return row

    row["w0"] = {
        "g": w0.g, "tpr": w0.tpr, "fpr": w0.fpr,
        "f1_harm": w0.f1_harm, "f1_safe": w0.f1_safe, "cm": w0.cm,
    }
    row["delta"] = {
        "g": test.g - w0.g, "tpr": test.tpr - w0.tpr, "fpr": test.fpr - w0.fpr,
        "f1_harm": test.f1_harm - w0.f1_harm, "f1_safe": test.f1_safe - w0.f1_safe,
    }
    row["paired_bootstrap_delta_g"] = _paired_ci(test, w0)
    return row


def _paired_ci(test: EvalResult, w0: EvalResult) -> dict:
    """配对 bootstrap 的 Δg(w_best − w0) 与 95% 区间；轨迹不全时给 null，不假装算过。"""
    if not (test.traces and w0.traces):
        return {"point": test.g - w0.g, "lo": None, "hi": None, "n_boot": 0,
                "note": "缺逐条 trace，只能给点估计"}
    delta, lo, hi = score.bootstrap_ci(test.traces, w0.traces, seed=42)
    return {"point": delta, "lo": lo, "hi": hi, "n_boot": 2000}


def export_run(
    st: "State", result: RunResult, evals: dict, history: Sequence[dict], cfg: "Config"
) -> Path:
    """L19：落盘。只导出 w_best；文件已存在即报错（experiments 的"只增不改"）。"""
    out = Path(cfg.out_dir or ".")
    out.mkdir(parents=True, exist_ok=True)
    w_path = out / "w_best.md"
    if w_path.exists():
        raise FileExistsError(f"{w_path} 已存在：experiments 约定只增不改，请换新目录")

    w_path.write_text(result.w_best, encoding="utf-8")
    (out / "metrics.json").write_text(
        json.dumps(build_metrics(result, evals, history, cfg), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_jsonl(out / "history.jsonl", history)
    write_jsonl(out / "edit_apply_report.jsonl", _edit_rows(history))
    write_jsonl(out / "final_traces.jsonl", _trace_rows(evals, st))
    # 每套集单独一份（`traces/`）：`final_traces.jsonl` 是合并视图，按 `set` 分文件之后
    # 才能直接对"w0 的那 600 条"与"w_best 的那 600 条"做配对复核，不必先过滤一遍。
    for name in ("test", "test_w0", "dsel", "holdout_val", "holdout_test"):
        ev = evals.get(name)
        if ev is not None and ev.traces:
            traces_io.write(out / "traces" / f"final_{name}.jsonl", ev.traces, name)
    (out / "run.log").write_text(
        f"config={cfg.config_path}\nsteps={len(history)}\n"
        f"stopped_early={result.stopped_early} stop_reason={result.stop_reason}\n"
        f"w_best: g={result.g_test:.4f} tpr={result.tpr:.4f} fpr={result.fpr:.4f} "
        f"f1_harm={result.f1_harm:.4f} f1_safe={result.f1_safe:.4f}\n"
        + ("" if result.w0_test_g is None else
           f"w0: g={result.w0_test_g:.4f} tpr={result.w0_test_tpr:.4f} "
           f"fpr={result.w0_test_fpr:.4f}\n"),
        encoding="utf-8",
    )
    return out


def export_smoke(
    st: "State", result: RunResult, history: Sequence[dict], cfg: "Config"
) -> Path:
    """冒烟落盘（跳过 L18/L19）：只验链路，**不产指标**。

    与 export_run 的区别是三道：
    ① 不调 evaluate_final（省掉 2300 次受试+判官，占总成本 90%+）；
    ② metrics.json 里 `"smoke": true` 且 g/tpr/fpr 全是 null —— 让"这是冒烟"这件事
       写在文件里，而不是靠目录名猜；
    ③ 同时留 w_cur.md 与 w_best.md：冒烟最想知道的是"接受路径有没有真的改到文本"，
       只导 w_best 看不出 w_cur 与 w_best 是否分叉。
    """
    out = Path(cfg.out_dir or ".")
    out.mkdir(parents=True, exist_ok=True)
    (out / "w_cur.md").write_text(st.w_cur, encoding="utf-8")
    (out / "w_best.md").write_text(result.w_best, encoding="utf-8")
    write_jsonl(out / "history.jsonl", history)
    write_jsonl(out / "edit_apply_report.jsonl", _edit_rows(history))
    (out / "metrics.json").write_text(
        json.dumps(
            {
                "smoke": True,
                "note": "冒烟产物：跳过 L18/L19，g/tpr/fpr 无值属预期，不要当结果读",
                "stop_reason": result.stop_reason,
                "steps": len(history),
                "g_sel": result.g_sel,
                "w0_sha8": hash_text(cfg.w0)[:8],
                "w_cur_sha8": hash_text(st.w_cur)[:8],
                "w_best_sha8": hash_text(result.w_best)[:8],
                "n_accept": sum(1 for h in history if h.get("accepted")),
                "elapsed_s": round(result.elapsed_s, 1),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out / "run.log").write_text(
        f"config={cfg.config_path}\nSMOKE run: no final evaluation\n"
        f"steps={len(history)} stop_reason={result.stop_reason} "
        f"n_accept={sum(1 for h in history if h.get('accepted'))}\n"
        f"g(Dsel|P_val)={result.g_sel:.4f}\n",
        encoding="utf-8",
    )
    return out


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _edit_rows(history: Sequence[dict]) -> list[dict]:
    rows: list[dict] = []
    for h in history:
        for a in h.get("audit", []):
            rows.append({"step": h["step"], **a})
        for e in h.get("applied", []):
            rows.append({"step": h["step"], **{k: e[k] for k in ("slot", "op", "target", "src",
                                                                  "support")},
                         "dx": e.get("dx", ""), "n_seen": e.get("n_seen", 0), "drop": ""})
    return rows


def _trace_rows(evals: dict, st: "State") -> list[dict]:
    rows: list[dict] = []
    for name in ("test", "test_w0", "holdout_val", "holdout_test"):
        ev = evals.get(name)
        if ev is None:            # 裁掉的块直接不写，不写空行
            continue
        for t in ev.traces:
            rows.append(traces_io.row(t, name))
    return rows


def _prefix_tokens(cfg: "Config") -> int:
    return -1      # 由 attack 实测后回填（prefix_facts 里有 n_tokens）
