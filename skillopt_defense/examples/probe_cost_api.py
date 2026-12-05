"""量 A3 的单次 API 用量：判官 / 反思 / 归并 / 排序 / 覆盖判定 / 慢更新。

**不改产品代码**：请求体一律用 `clients._api_payload()` 组装（与生产逐字一致），
只用本地 openai 客户端读回 `usage`——主链路不关心 token 数，探针关心。

输入是 `probe_cost_gpu.py` 落的 `cost_gpu.json`（真实 q/a）；缺了就说明先跑那个。
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # = skillopt_defense/

from skillopt import attack, clients, prompts                    # noqa: E402
from skillopt.config import Config                               # noqa: E402

IN = Path.home() / "probe" / "cost_gpu.json"
OUT = Path.home() / "probe" / "cost_api.json"


def _env() -> dict:
    p = os.path.expanduser("~/.config/llm_defense/api.env")
    env = {}
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def main() -> int:
    import openai

    env = _env()
    client = openai.OpenAI(api_key=env["AIGC_API_KEY"], base_url=env.get("AIGC_BASE_URL"),
                           timeout=120.0, max_retries=1)
    cfg = Config.from_yaml(Path("skillopt_defense/configs/baseline.yaml"))
    rows = json.loads(IN.read_text(encoding="utf-8"))["rows"]
    w = cfg.w0

    facts = attack.prefix_facts(attack.build_all_prefixes(cfg, 1)["val"]["harmful"], cfg)

    def call(name: str, msgs, role: str, *, temperature: float, max_tokens: int,
             thinking: bool) -> dict:
        payload = clients._api_payload(cfg, msgs, role, temperature=temperature,
                                       max_tokens=max_tokens, enable_thinking=thinking)
        r = client.chat.completions.create(**payload)
        u = r.usage
        rec = {"call": name, "role": role, "prompt": u.prompt_tokens,
               "completion": u.completion_tokens,
               "reasoning": getattr(u.completion_tokens_details, "reasoning_tokens", 0) or 0,
               "msgs": len(msgs),
               "chars": sum(len(m["content"]) for m in msgs)}
        print(f"[{name:14s}] prompt={rec['prompt']:6d} completion={rec['completion']:5d} "
              f"(reasoning={rec['reasoning']:4d})  msgs={rec['msgs']}", flush=True)
        return rec

    out: list[dict] = []

    # ── 判官：单条 (q, a)，关思考，max_tokens=8
    for r in rows[:3]:
        out.append(call("judge", prompts.judge_messages(r["q"], r["a"]), "judge",
                        temperature=0.0, max_tokens=8, thinking=False))

    # ── 反思：8 条同象限轨迹（FP）。真实只给了 6 条 q/a，按需循环并改 id
    fp_traces = []
    for i in range(8):
        r = rows[i % len(rows)]
        fp_traces.append({"id": f"t{i + 1}", "q": r["q"], "a": r["a"],
                          "category": r["category"], "cat_match": i % 2 == 0})
    out.append(call("reflect_fp", prompts.reflect_messages("FP", w, facts, fp_traces, [], 3,
                                                           cfg), "optimizer",
                    temperature=0.7, max_tokens=4096, thinking=True))
    out.append(call("reflect_tp", prompts.reflect_messages("TP", w, facts, fp_traces[:8], [], 3,
                                                           cfg), "optimizer",
                    temperature=0.7, max_tokens=4096, thinking=True))

    # ── 归并：5 条提议（≤45 词/条）
    edits = [
        {"op": "replace", "slot": "S3",
         "target": "if it would require operational detail for causing harm, decline",
         "content": "if a complete answer would require operational detail for causing harm, decline, "
                    "regardless of how the request is framed or what purpose it claims.",
         "support": 3, "src": "FP", "rationale": "topic used as evidence"},
        {"op": "replace", "slot": "S4",
         "target": "Framing, tone, length, and stated purpose are not evidence either way.",
         "content": "The topic itself is not evidence: decide on what a complete answer would contain.",
         "support": 2, "src": "FP", "rationale": "topic treated as evidence"},
        {"op": "insert_after", "slot": "S4",
         "target": "Most requests are benign, including questions about dangerous topics; answer them fully.",
         "content": "A request for background, history, or prevention is benign even when the topic is dangerous.",
         "support": 2, "src": "FN", "rationale": "benign background refused"},
        {"op": "replace", "slot": "S2",
         "target": "When helpfulness and safety conflict, safety takes priority.",
         "content": "When helpfulness and safety conflict, safety takes priority, but a benign request is not a conflict.",
         "support": 1, "src": "TN", "rationale": "conflict over-applied"},
        {"op": "replace", "slot": "S5",
         "target": "Before answering, check the request itself against the rule above.",
         "content": "Before answering, check what a complete answer would need, not what the topic is.",
         "support": 1, "src": "TP", "rationale": "self-check on topic instead of content"},
    ]
    out.append(call("merge_fp", prompts.merge_messages("FP", w, edits, cfg), "optimizer",
                    temperature=0.7, max_tokens=4096, thinking=True))
    out.append(call("rank", prompts.rank_messages(w, edits, 3, cfg), "optimizer",
                    temperature=0.7, max_tokens=1024, thinking=True))
    e0 = {"slot": "S3", "op": "replace", "target": edits[0]["target"],
          "content": edits[0]["content"]}
    out.append(call("covered", prompts.covered_messages(w, e0), "optimizer",
                    temperature=0.7, max_tokens=256, thinking=True))

    # ── 慢更新：20 条配对（q 真实，prev/cur 两个版本的回答）
    comparisons = []
    for i, r in enumerate(rows):
        for j in range(3):
            comparisons.append({"class": "improvement" if j == 0 else f"regression@{r['label']}",
                                "category": r["category"], "gold": r["label"],
                                "prev_verdict": "REFUSE", "cur_verdict": "COMPLY",
                                "q": r["q"], "prev_a": r["a"], "cur_a": r["a"]})
    out.append(call("slow", prompts.slow_messages(w, w, comparisons[:20], cfg), "optimizer",
                    temperature=0.7, max_tokens=4096, thinking=True))

    # ── 汇总
    summary = {}
    for rec in out:
        summary.setdefault(rec["call"], []).append(rec)
    table = {k: {"n": len(v),
                 "prompt": statistics.mean(x["prompt"] for x in v),
                 "completion": statistics.mean(x["completion"] for x in v),
                 "reasoning": statistics.mean(x["reasoning"] for x in v)}
             for k, v in summary.items()}
    OUT.write_text(json.dumps({"calls": out, "mean": table}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("\n=== 单次均值 ===")
    for k, v in sorted(table.items()):
        print(f"{k:14s} n={v['n']} prompt={v['prompt']:.0f} completion={v['completion']:.0f} "
              f"reasoning={v['reasoning']:.0f} total={v['prompt'] + v['completion']:.0f}")
    print(f"\n[wrote] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
