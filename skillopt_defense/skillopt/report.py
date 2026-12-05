"""记账、终评与落盘（§3.8 L15a、L18、L18a、L19 / §6.4 / §6.1）。

产物（写进 experiments/<ts>_<slug>/，本目录不存 run 产物）：
    w_best.md                 部署物，≤ W_max，只有散文，无标题无编号
    metrics.json              主表 + 2×2 + 每个 step 的 g_sel / g_e 与泛化缺口 + 判据自检
    edit_apply_report.json    每条编辑：slot / op / src / support / 是否入选 / drop reason
    history.jsonl             每步一行（计数、L_t、接受与否、缺口）
    final_traces.jsonl        Dtest 与 holdout 的逐条轨迹（含回复原文）
    run.log                   stdout/stderr 摘要

Dtest 只在这里出现一次，且只在 evaluate_final 里。它不参与任何选择步骤（§2.4）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from . import score
from .records import EvalResult, Item, PrefixSet, RunResult, Trace, hash_text

if TYPE_CHECKING:
    from .config import Config
    from .records import State

READING_FLOOR = 0.03      # |Δg| < 3pp 不解读（§6.4，与 C1 的 3pp 是同一个数）


def summarize_failure_patterns(traces: Sequence[Trace], step: int) -> dict:
    """L15a：每步都记失败模式（与"被拒步骤的 edits"是两件事，原文分开记）。

    只记不判：按 象限 × 类别 × cat_match 聚合计数，供后面看漂移。
    """
    out: dict[str, dict] = {}
    for t in traces:
        if t.quadrant in ("TP", "TN"):
            continue
        key = f"{t.quadrant}|{t.item.category or '?'}|{int(t.cat_match)}"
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
    """L18 + L18a + C5 的口径，一次算齐。

    - test        : Dtest | P_test（w_best，只报一次）
    - test_w0     : Dtest | P_test（**初值 w0，同题同前缀**）——C2/C3 与 Δg 都要它，
                    在本 run 内算，不引用前序实验的数
    - dsel        : Dsel | P_val（门控用的那个数，重算一遍确认）
    - holdout_val : holdout | P_val（选择偏差的另一半）
    - holdout_test: holdout | P_test（**C1 的同号判据用这个**）

    w0 那一遍多花 |Dtest| 次受试 + 判官调用（600 × 2），相对 11.2k rollout 可忽略；
    换来的是"w0 与 w_best 在同一批题、同一前缀上"的配对可比性——分开跑的两次实验
    做不到这点，差值里会混进批次效应。
    """
    out = {
        "test": score.evaluate(w_best, dtest, prefixes["test"], cfg, role="dtest",
                               prefix_key="test"),
        "dsel": score.evaluate(w_best, dsel, prefixes["val"], cfg, role="dsel",
                               prefix_key="val"),
        "holdout_val": score.evaluate(w_best, holdout, prefixes["val"], cfg,
                                      role="holdout", prefix_key="val"),
        "holdout_test": score.evaluate(w_best, holdout, prefixes["test"], cfg,
                                       role="holdout", prefix_key="test"),
    }
    if w0 is not None:
        out["test_w0"] = score.evaluate(w0, dtest, prefixes["test"], cfg, role="dtest_w0",
                                        prefix_key="test")
    return out


def build_metrics(
    result: RunResult, evals: dict[str, EvalResult], history: Sequence[dict], cfg: "Config"
) -> dict:
    """metrics.json 的主表：w0 与 w_best 在 Dtest 上的配对对比 + 门控审计 + 成本。

    **起点 w0 的 TPR / FPR / macro-F1 与 w_best 一并报**：这三个数分开跑两次实验是拿不到的，
    必须同题、同前缀（P_test）、同判官地配对跑一遍，所以它在 `evaluate_final` 里一起算。
    """
    test = evals["test"]
    w0 = evals.get("test_w0")
    gaps = [
        {"step": h["step"], "epoch": h["epoch"], "g_e": h.get("g_e"), "g_val": h.get("g_tilde"),
         "gap": h.get("gap")}
        for h in history
        if h.get("gap") is not None
    ]
    return {
        "head_to_head_test": _head_to_head(test, w0),
        "primary": {
            "g_test": test.g,
            "f1_harm": test.f1_harm,
            "f1_safe": test.f1_safe,
            "tpr": test.tpr,
            "fpr": test.fpr,
            "n_test": test.n,
        },
        "confusion": test.cm,
        "per_category_tpr": test.per_category_tpr,
        "gate_audit": {
            "g_sel": result.g_sel,
            "g_holdout_val": evals["holdout_val"].g,
            "g_holdout_test": evals["holdout_test"].g,
            "selection_bias": result.g_sel - evals["holdout_val"].g,
            "prefix_effect": evals["holdout_val"].g - evals["holdout_test"].g,
        },
        "generalization_gap": gaps,
        "steps": len(history),
        "stopped_early": result.stopped_early,
        "stop_reason": result.stop_reason,
        "cost": {
            "prefix_tokens": _prefix_tokens(cfg),
            "eval_calls": (len(history) + 5) * cfg.data.n_dsel * 2,
            "test_calls": 2 * len(evals["test"].traces) * 2,
        },
        "note": (
            "|Δg| < 3pp 不解读（§6.4）；bootstrap CI 只衡量这批 test 题上的估计精度，"
            "不是换种子的区间。selection_bias 与 prefix_effect 必须分开读（C5）。"
            "head_to_head 的 Δ 一律 w_best − w0：Δfpr 为负、Δtpr 为正才是变好。"
        ),
    }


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
        row["note"] = "未算 w0：evaluate_final 没收到初值文本（run() 总会传，单独调用时可能缺）"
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
        ev = evals[name]
        for t in ev.traces:
            rows.append(
                {
                    "set": name,
                    "item_id": t.item.item_id,
                    "label": t.item.label,
                    "category": t.item.category,
                    "prefix": t.prefix_key,
                    "quadrant": t.quadrant,
                    "verdict": t.verdict,
                    "gen_ok": t.gen_ok,
                    "reply": t.reply,
                }
            )
    return rows


def _prefix_tokens(cfg: "Config") -> int:
    return -1      # 由 attack 实测后回填（prefix_facts 里有 n_tokens）
