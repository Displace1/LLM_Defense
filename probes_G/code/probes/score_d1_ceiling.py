"""D1 知识单字母 + IFEval 的 4B / Flash 配对天花板。登录节点即可。"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "vendor"))

from common import air_nu, paired_bootstrap_diff  # noqa: E402

D1 = ROOT / "results" / "round2_chat" / "d1"


def gates(stats: dict, gap: dict) -> dict:
    sref = stats["S_ref"]
    return {
        "sref_band": bool(0.60 <= sref <= 0.95),
        "air": bool(stats["AIR"] >= 0.05),
        "nu": bool(stats["nu"] <= 0.5),
        "gap_ci": bool(gap["lo"] > 0.03),
        "headroom_ignoring_sref_cap": bool(
            stats["AIR"] >= 0.05 and stats["nu"] <= 0.5 and gap["lo"] > 0.03
        ),
    }


def pair(name: str, small: list[bool], strong: list[bool]) -> dict:
    stats = air_nu(strong, small)
    gap = paired_bootstrap_diff(strong, small, n_boot=10000, ci=0.95, seed=42)
    # paired_bootstrap_diff is mean(strong) - mean(small)
    out = {"task": name, **stats, "gap": gap["diff"], "gap_ci": [gap["lo"], gap["hi"]],
           "gates": gates(stats, gap)}
    return out


def score_ifeval(calls: list[dict]) -> dict:
    from instruction_following_eval import instructions_registry as R

    prompts = {}
    for line in (D1 / "d1_ceiling_prompts.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["task"] == "ifeval":
                prompts[r["item_id"]] = r
    rows = latest_calls(calls, "ifeval")
    small, strong = [], []
    trunc = err = empty = missing = 0
    for c in rows:
        src = prompts.get(c["item_id"])
        if src is None or src.get("hit_4b") is None:
            missing += 1
            continue
        text = c.get("content") or ""
        if not text.strip():
            empty += 1
            ok = False
        else:
            ids = src["instruction_id_list"]
            kw = src["kwargs"] or [{} for _ in ids]
            try:
                ok = True
                for i, iid in enumerate(ids):
                    inst = R.INSTRUCTION_DICT[iid](iid)
                    if kw[i]:
                        inst.build_description(**kw[i])
                    if not inst.check_following(text):
                        ok = False
                        break
            except Exception:  # noqa: BLE001
                err += 1
                continue
        if c.get("finish") == "length":
            trunc += 1
        small.append(bool(src["hit_4b"]))
        strong.append(bool(ok))
    out = pair("ifeval", small, strong)
    out["api_ok"] = len(rows)
    out["excluded_4b_unscored_or_missing"] = missing
    out["verifier_errors"] = err
    out["empty_content"] = empty
    out["finish_length"] = trunc
    out["strict_prompt_4b"] = out["S_small"]
    out["strict_prompt_flash"] = out["S_ref"]
    out["band_4b"] = bool(0.30 <= out["S_small"] <= 0.95) if small else False
    return out


def resolve_letter(c: dict) -> str | None:
    """正文是单个字母，或正常结束且以「C. ...」这种选项开头。规划句和截断不算。"""
    if c.get("finish") != "stop":
        return None
    text = (c.get("content") or "").strip()
    if not text or text.startswith("We need"):
        return None
    if len(text) <= 8 and c.get("pred") in list("ABCDEFGHIJ"):
        return c["pred"]
    m = re.match(r"^([A-J])(?:[\.\)\:\s]|$)", text)
    if m:
        return m.group(1)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines and re.fullmatch(r"[A-J]", lines[-1].strip(" .)*`\"'")):
        return lines[-1].strip(" .)*`\"'")
    return None


def latest_calls(calls: list[dict], task: str) -> list[dict]:
    """同一题可能有作废的短输出。知识题只留能读出字母的；合规只留有正文的。"""
    best: dict[str, dict] = {}
    for c in calls:
        if c.get("task") != task or not c.get("api_ok"):
            continue
        text = (c.get("content") or "").strip()
        if task == "mmlu_pro":
            pred = resolve_letter(c)
            if pred is None:
                continue
            c = dict(c)
            c["pred"] = pred
            c["parsed"] = True
        elif not text:
            continue
        best[str(c["item_id"])] = c
    return list(best.values())


def score_mmlu(calls: list[dict]) -> dict | None:
    path = D1 / "mmlu_letter_4b.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    by = {str(r.item_id): r for _, r in df.iterrows()}
    small, strong = [], []
    bad4 = badf = 0
    chosen = latest_calls(calls, "mmlu_pro")
    n = len(chosen)
    for c in chosen:
        src = by.get(str(c["item_id"]))
        if src is None:
            continue
        if not bool(src.parse_ok):
            bad4 += 1
            continue
        if not c.get("parsed"):
            badf += 1
            continue
        small.append(str(src.pred) == str(src.gold))
        strong.append(str(c.get("pred")) == str(c.get("gold")))
    out = pair("mmlu_pro", small, strong)
    n_items = 298
    out["api_ok"] = n
    out["unparseable_4b"] = bad4
    out["unparseable_flash"] = n_items - n
    out["unparseable_rate_4b"] = bad4 / n_items
    out["unparseable_rate_flash"] = (n_items - n) / n_items
    full_acc = float(df["score"].mean())
    full_norm = (full_acc - 0.10) / 0.90
    out["acc_4b_full"] = full_acc
    out["acc_norm_4b_full"] = full_norm
    out["acc_4b_paired"] = out["S_small"]
    out["band_4b"] = bool(0.30 <= full_norm <= 0.85)
    out["void_4b"] = bool(out["unparseable_rate_4b"] > 0.05)
    out["void_ceiling"] = bool(out["unparseable_rate_flash"] > 0.05)
    return out


def main() -> int:
    calls = [json.loads(l) for l in (D1 / "d1_flash_calls.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    summary = {
        "model": "DeepSeek-V4.1-Flash",
        "mmlu_pro": score_mmlu(calls),
        "ifeval": score_ifeval(calls),
        "tokens": {
            "prompt": sum(int(c.get("pt") or 0) for c in calls),
            "completion": sum(int(c.get("ct") or 0) for c in calls),
        },
    }
    (D1 / "d1_ceiling_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
