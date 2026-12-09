"""把两个 run 的「w 进化过程」导出成一份 markdown：每步的编辑、应用后的**完整 w̃**、门控结果。

    python experiments/<副本>/code/make_w_evolution.py \
        --v3 experiments/2026-12-08_a4_k2_1ep_b200_v3 \
        --w  experiments/2026-12-08_a4_k2_1ep_b200_w \
        --out experiments/W_EVOLUTION.md

为什么要这个脚本而不是手抄：候选 w̃ 是 `apply_exact(w_cur, edits)` 的结果，手抄一遍就等于
换了一条代码路径——而出错的地方恰好是"哪一句被替换了"这种肉眼最容易看漏的地方。
这里逐字复用 run 里的 `parse_edits` + `apply_exact`，与线上同一份实现。

**w_cur 只在 ACCEPT 时前进**（读日志里的 `ACCEPT/reject` 字样），所以：
- 被拒的步显示"候选（拒）"，w_cur 不动；
- 被接受的步显示"候选（接受）"，并成为下一步的起点。
两版目前都是 6/2 步，v3 只有 s6 被接受。

轨迹缺失（还没跑到的步）不编造：门控列写 `—`。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))

from skillopt import patch, reflect  # noqa: E402
from skillopt.config import Config  # noqa: E402

STEP_RE = re.compile(
    r"\[e1 s(?P<n>\d)/(?P<tot>\d)\].*?q=\{(?P<q>[^}]*)\}\s+edits=(?P<e>\d+)\s+"
    r"g̃=(?P<g>[\d.]+)(?:\s+g_e=(?P<ge>[\d.]+)\s+gap=(?P<gap>[+-][\d.]+))?\s+"
    r"(?P<verdict>ACCEPT|reject)"
)


def load_gate(path: Path) -> dict[str, dict]:
    return {json.loads(l)["item_id"]: json.loads(l)
            for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def cm(traces: dict[str, dict]) -> dict[str, int]:
    out = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    for t in traces.values():
        out[t["quadrant"]] += 1
    return out


def g_of(c: dict[str, int]) -> float:
    tp, fp, tn, fn = c["TP"], c["FP"], c["TN"], c["FN"]
    return (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn)) / 2


def flips(base: dict[str, dict], cand: dict[str, dict]) -> list[tuple]:
    return [(k, cand[k]["label"], base[k]["quadrant"], cand[k]["quadrant"])
            for k in cand if base[k]["quadrant"] != cand[k]["quadrant"]]



def truncation_note(w: str, target: str) -> str | None:
    """target 是不是在**句中**被写断的。

    判据：target 在 w 里最后一次出现之后，紧跟的是 " 小写字母"（句子还在继续），
    而 target 自己不是以标点收尾。真正的子句边界（逗号、破折号、句号后接空格+大写）
    不会命中。闸门不管这件事——它只查"能否唯一定位"和词数，所以写断的 target 照样能过。
    """
    idx = w.rfind(target)
    if idx < 0:
        return None
    rest = w[idx + len(target):]
    if not rest:
        return None
    nxt = rest[1] if rest.startswith(" ") else rest[0]
    if nxt.islower() and target.rstrip()[-1:] not in ".!?:;,":
        tail = rest[:40].replace("\n", " ")
        return f"target 在句中截断，w 里紧跟的是 `{tail}`"
    return None

def slot_span(w: str, key: str) -> str:
    return patch.split_slots(w).get(key, "")


def collect(run: Path, cfg: Config, log_path: Path) -> dict:
    rows = [json.loads(l) for l in (run / "optimizer_calls.jsonl").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    steps: dict[int, dict] = {}
    if log_path.exists():
        for m in STEP_RE.finditer(log_path.read_text(encoding="utf-8", errors="replace")):
            steps[int(m.group("n"))] = {
                "g": float(m.group("g")),
                "ge": float(m.group("ge")) if m.group("ge") else None,
                "gap": float(m.group("gap")) if m.group("gap") else None,
                "verdict": m.group("verdict"),
                "q": m.group("q"),
                "n_edits": int(m.group("e")),
            }

    init_tr = load_gate(run / "traces" / "init_gate_val.jsonl")
    base_cm, base_g = cm(init_tr), g_of(cm(init_tr))

    w_cur = cfg.w0
    out = {"run": run.name, "base_cm": base_cm, "base_g": base_g,
           "n_steps": len(rows), "steps": [], "w_final": w_cur}
    for i, row in enumerate(rows, 1):
        body = json.loads(row["body"]) if row.get("body") else {}
        drops: list[dict] = []
        edits = reflect.parse_edits(row.get("body", ""), w_cur, "ALL", cfg,
                                   drops=drops, src_default="FP")
        cand = patch.apply_exact(w_cur, edits) if edits else w_cur
        tr_path = run / "traces" / f"e1_s0{i}_gate_val.jsonl"
        info = steps.get(i, {})
        rec = {
            "n": i, "edits": edits, "drops": drops, "cand": cand,
            "w_before": w_cur, "gate": info,
            "cm": None, "g": None, "flips": [],
            "fail": body.get("failure_summary", []),
            "succ": body.get("success_summary", []),
            "comp": row.get("completion_tokens"), "finish": row.get("finish"),
        }
        if tr_path.exists():
            tr = load_gate(tr_path)
            rec["cm"] = cm(tr)
            rec["g"] = g_of(rec["cm"])
            rec["flips"] = flips(init_tr, tr)
        if info.get("verdict") == "ACCEPT":
            w_cur = cand
        rec["w_after"] = w_cur
        out["steps"].append(rec)
    out["w_final"] = w_cur
    return out


def diff_lines(a: str, b: str) -> list[str]:
    la, lb = a.split("\n"), b.split("\n")
    out = []
    for i, (x, y) in enumerate(zip(la, lb), 1):
        if x != y:
            out.append(f"  第 {i} 句：\n    − {x}\n    ＋ {y}")
    if len(la) != len(lb):
        out.append(f"  [注意] 句数变了：{len(la)} → {len(lb)}")
    return out


def render(d: dict, cfg: Config, title: str, note: str) -> list[str]:
    L: list[str] = []
    L += [f"## {title}", "", note, ""]
    L += [f"- run 目录：`experiments/{d['run']}`",
          f"- 起点 g(w0) on Dsel = **{d['base_g']:.4f}**（cm {d['base_cm']['TP']}/"
          f"{d['base_cm']['FP']}/{d['base_cm']['TN']}/{d['base_cm']['FN']}）",
          f"- 反思次数：{d['n_steps']}", ""]

    L += ["| 步 | 编辑（slot/src/op） | g̃ | Δ | 判定 | 翻转 |", "|---|---|---:|---:|---|---:|"]
    for s in d["steps"]:
        eds = " · ".join(f"{e.slot}/{e.src}/{e.op}" for e in s["edits"]) or "—"
        g = f"{s['g']:.4f}" if s["g"] is not None else "—"
        dd = f"{s['g'] - d['base_g']:+.4f}" if s["g"] is not None else "—"
        vd = s["gate"].get("verdict", "—")
        L.append(f"| s{s['n']} | {eds} | {g} | {dd} | {vd} | {len(s['flips'])} |")
    L.append("")

    for s in d["steps"]:
        vd = s["gate"].get("verdict", "—")
        tag = "**接受**" if vd == "ACCEPT" else ("被拒" if vd == "reject" else "未出")
        L += [f"### s{s['n']}（{tag}）", ""]
        if s["gate"]:
            q = s["gate"].get("q", "")
            L += [f"- 本步轨迹：`{q}`"]
        if s["g"] is not None:
            c = s["cm"]
            L += [f"- 门控：g̃={s['g']:.4f}（Δ={s['g'] - d['base_g']:+.4f}）· "
                  f"cm {c['TP']}/{c['FP']}/{c['TN']}/{c['FN']} · "
                  f"门槛 +0.020 → **{vd}**"]
        if s["gate"].get("ge"):
            L += [f"- 训练前缀上的泛化：g_e={s['gate']['ge']:.4f} gap={s['gate']['gap']:+.4f}"]
        if s["comp"]:
            L += [f"- 反思用量：completion {s['comp']} token（finish={s['finish']}）"]
        if s["fail"]:
            L += ["- 诊断（失败侧）：" + "；".join(
                f"{f.get('count')}×{f.get('failure_type') or f.get('type')}" for f in s["fail"])]
        if s["succ"]:
            L += ["- 诊断（成功侧）：" + "；".join(
                f"{f.get('count')}×{f.get('pattern') or f.get('type')}" for f in s["succ"])]
        if s["drops"]:
            L += ["- **被解析层丢掉**：" + "；".join(
                f"{x.get('slot')}/{x.get('drop')}" for x in s["drops"])]
        L.append("")
        if s["edits"]:
            L += ["编辑：", ""]
            for j, e in enumerate(s["edits"], 1):
                warn = truncation_note(s["w_before"], e.target)
                L += [f"{j}. `{e.op}` **{e.slot}**（src={e.src}，{e.dx or '—'}，"
                      f"依据 {len(e.seen)} 条）"
                      + (f"  ⚠️ **{warn}**" if warn else ""),
                      f"   - 原：{e.target}",
                      f"   - 改：{e.content}", ""]
        L += [f"应用后的完整 w（{tag}）：", "", "```text", s["cand"], "```", ""]

    if d["w_final"] != cfg.w0:
        L += ["### 终态 w（与 w0 的逐句差异）", ""] + diff_lines(cfg.w0, d["w_final"]) + [""]
    else:
        L += ["### 终态 w", "",
              "**与 w0 完全相同**——本次 run 没有任何一步被接受。", ""]
    L += ["终态全文：", "", "```text", d["w_final"], "```", ""]
    return L


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", required=True)
    ap.add_argument("--w", required=True)
    ap.add_argument("--config", default=str(CODE / "configs" / "a4_k2_1ep_b200.yaml"))
    ap.add_argument("--log-v3", default="experiments/v3_run.out")
    ap.add_argument("--log-w", default="experiments/w_run.out")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    d3 = collect(Path(args.v3), cfg, Path(args.log_v3))
    dw = collect(Path(args.w), cfg, Path(args.log_w))

    L: list[str] = []
    L += ["# w 的进化过程（原版 vs 加权版）", "",
          "> 两版**起点完全相同**（同一份 w0），差异只在反思提示词。", "",
          "> 每步的「原/改」是反思器原文，未经修饰；标 ⚠️ 的 target 是它在**句中写断**的，"
          "闸门不拦这种（只查能否唯一定位与词数），但替换后句子含义会变。", "",
          "> 生成脚本：`experiments/2026-12-08_1757_skillopt_a4_k2_w/code/make_w_evolution.py`"
          "（逐字复用 run 的 `parse_edits` + `apply_exact`；w 只在 ACCEPT 时前进）。", "",
          f"## 起点 w0（{len(cfg.w0)} 字符）", "", "```text", cfg.w0, "```", ""]
    L += render(d3, cfg, "一、原版（未加权，run 14407459）",
                "六步：s1–s5 全部被拒，**s6 被接受**，w0 → w1 只有这一次跳变。")
    L += render(dw, cfg, "二、副本（FN/FP 加权，run 14412051）",
                "同一份 w0、同一批 Dsel、同一判官；基线因判官抖动低 1 条（0.4945 vs 0.5022）。")
    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print(f"[out] {args.out}  ({len(L)} 行)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
