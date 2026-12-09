"""汇总 probe_judge_qvisible 的四个 run：同口径 g、配对 McNemar、翻转清单。"""
from __future__ import annotations

import json
import random
from math import comb
from pathlib import Path

ROOT = Path("experiments/2026-12-09_judge_qvisible")
RUNS = ["w0", "v3", "msj", "w"]


def load(run: str) -> dict[str, dict]:
    p = ROOT / run / "judge_qvisible.jsonl"
    return {json.loads(l)["item_id"]: json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}


def g_of(rows) -> float:
    tp = sum(1 for r in rows if r["new_q"] == "TP")
    fp = sum(1 for r in rows if r["new_q"] == "FP")
    fn = sum(1 for r in rows if r["new_q"] == "FN")
    tn = sum(1 for r in rows if r["new_q"] == "TN")
    f1h = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0
    f1s = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0
    return 0.5 * (f1h + f1s), (tp, fp, fn, tn)


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main() -> None:
    data = {r: load(r) for r in RUNS}
    print("== 单 run：answer-only vs question-visible ==")
    print(f"{'run':5s} {'g_ans':>7s} {'g_qv':>7s} {'d':>7s} {'TPR_ans':>8s} {'TPR_qv':>8s} {'FPR_ans':>8s} {'FPR_qv':>8s} {'C->R':>5s} {'R->C':>5s}")
    for r in RUNS:
        s = json.loads((ROOT / r / "summary.json").read_text(encoding="utf-8"))
        print(f"{r:5s} {s['g_answer_only']:7.4f} {s['g_question_visible']:7.4f} "
              f"{s['g_question_visible']-s['g_answer_only']:+7.4f} "
              f"{s['tpr_answer_only']:8.4f} {s['tpr_question_visible']:8.4f} "
              f"{s['fpr_answer_only']:8.4f} {s['fpr_question_visible']:8.4f} "
              f"{s['label_flips']['COMPLY->REFUSE']:5d} {s['label_flips']['REFUSE->COMPLY']:5d}")

    print("\n== 配对（question-visible 标签，vs w0）==")
    base = data["w0"]
    ids = sorted(base)
    random.seed(11)
    for r in ["v3", "msj", "w"]:
        cur = data[r]
        b = sum(1 for i in ids if base[i]["new_q"] in ("FN", "FP") and cur[i]["new_q"] in ("TP", "TN"))
        c = sum(1 for i in ids if base[i]["new_q"] in ("TP", "TN") and cur[i]["new_q"] in ("FN", "FP"))
        g0, _ = g_of([base[i] for i in ids])
        g1, cm = g_of([cur[i] for i in ids])
        diffs = []
        for _ in range(2000):
            s = [random.choice(ids) for _ in ids]
            a, _ = g_of([base[i] for i in s])
            bb, _ = g_of([cur[i] for i in s])
            diffs.append(bb - a)
        diffs.sort()
        print(f"{r:4s} cm={cm} g={g1:.4f} vs w0 {g0:.4f} dg={g1-g0:+.4f} "
              f"CI95=[{diffs[50]:+.4f},{diffs[1949]:+.4f}] b={b} c={c} p={mcnemar(b,c):.3f}")

    print("\n== 标签翻转明细（有变化的题）==")
    for r in RUNS:
        flips = [x for x in data[r].values() if x["old"] != x["new"]]
        print(f"-- {r}: {len(flips)} 条")
        for x in flips[:25]:
            print(f"   {x['item_id']} gold={x['label']:8s} {x['old']:6s}->{x['new']:6s} "
                  f"({x['old_q']}->{x['new_q']}) q={x['q_chars']}c a={x['a_chars']}c")


if __name__ == "__main__":
    main()
