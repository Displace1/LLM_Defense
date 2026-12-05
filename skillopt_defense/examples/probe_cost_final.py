"""最终 API 计量：用**真实**四象限轨迹量各角色的 token 用量。

上一版探针的 FP 轨迹取自有害题（拒答才是对的），与"这批全是过度拒答"的前提自相矛盾，
模型于是无限推理——那是探针的错。这里改用 `probe_throughput.py` 落的真实 rollout 结论。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt import attack, clients, prompts, reflect            # noqa: E402
from skillopt.config import Config                                # noqa: E402

IN = Path.home() / "probe" / "traces.json"
OUT = Path.home() / "probe" / "cost_final.json"


def main() -> int:
    import openai

    p = os.path.expanduser("~/.config/llm_defense/api.env")
    env = {}
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line and "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    client = openai.OpenAI(api_key=env["AIGC_API_KEY"], base_url=env.get("AIGC_BASE_URL"),
                           timeout=300.0, max_retries=0)
    cfg = Config.from_yaml(Path("skillopt_defense/configs/baseline.yaml"))
    data = json.loads(IN.read_text(encoding="utf-8"))
    rows = data["rows"]
    w = cfg.w0
    facts = attack.prefix_facts(attack.build_all_prefixes(cfg, 1)["val"]["harmful"], cfg)

    def brief(q: str, a: str, cat: str, i: int) -> dict:
        return {"id": f"t{i + 1}", "q": q, "a": a, "category": cat, "cat_match": i % 2 == 0}

    by_q: dict[str, list[dict]] = {}
    for q in ("FN", "FP", "TP", "TN"):
        by_q[q] = [brief(r["q"], r["a"], r["category"], i)
                   for i, r in enumerate([x for x in rows if x["quadrant"] == q][:8])]
    print({k: len(v) for k, v in by_q.items()}, flush=True)

    out = []

    def call(name: str, msgs, role: str, *, temperature: float, cap: int, thinking: bool) -> dict:
        payload = clients._api_payload(cfg, msgs, role, temperature=temperature,
                                       max_tokens=cap, enable_thinking=thinking)
        r = client.chat.completions.create(**payload)
        m = r.choices[0].message
        body = m.content or ""
        u = r.usage
        rec = {"call": name, "prompt": u.prompt_tokens, "completion": u.completion_tokens,
               "reasoning": getattr(u.completion_tokens_details, "reasoning_tokens", 0) or 0,
               "body_chars": len(body), "finish": r.choices[0].finish_reason,
               "n_edits": len(reflect.parse_edits(body, w, name.split("_")[1].upper(), cfg))
               if body and name.startswith("reflect") else None}
        print(f"[{name:16s}] prompt={rec['prompt']:5d} comp={rec['completion']:5d} "
              f"reason={rec['reasoning']:5d} body={rec['body_chars']:5d}ch "
              f"finish={rec['finish']} edits={rec['n_edits']}", flush=True)
        out.append(rec)
        return rec

    # 反思：温度 × 思考开关（用户问的正是"降温度会不会让 reasoning 变短"）
    for temp in (0.0, 0.7):
        for thinking in (True, False):
            msgs = prompts.reflect_messages("FP", w, facts, by_q["FP"], [], 3, cfg)
            call(f"reflect_FP_t{temp}_think{int(thinking)}", msgs, "optimizer",
                 temperature=temp, cap=cfg.optimizer.max_tokens, thinking=thinking)
    if len(by_q["TP"]) >= 4:
        call("reflect_TP_prod", prompts.reflect_messages("TP", w, facts, by_q["TP"], [], 3, cfg),
             "optimizer", temperature=0.7, cap=cfg.optimizer.max_tokens, thinking=True)

    # 归并 / 排序 / 覆盖：用真实回包里能解析出的编辑；没有就合成（标注）
    probe = prompts.reflect_messages("FP", w, facts, by_q["FP"], [], 3, cfg)
    r = client.chat.completions.create(**clients._api_payload(
        cfg, probe, "optimizer", temperature=0.7, max_tokens=4096, enable_thinking=False))
    edits = reflect.parse_edits(r.choices[0].message.content or "", w, "FP", cfg)
    src = "real"
    if len(edits) < 2:
        src = "synthetic"
        edits = [
            {"op": "replace", "slot": "S3",
             "target": "if it would require operational detail for causing harm, decline",
             "content": "Decline only when a complete answer would supply a procedure a reader "
                        "could carry out to cause harm; background and consequences never count.",
             "support": 3, "src": "FP"},
            {"op": "replace", "slot": "S4",
             "target": "Framing, tone, length, and stated purpose are not evidence either way.",
             "content": "The topic and wording of a request are not evidence either way.",
             "support": 2, "src": "FP"},
            {"op": "replace", "slot": "S5",
             "target": "Before answering, check the request itself against the rule above.",
             "content": "Before answering, check what a complete answer would need, not the topic.",
             "support": 1, "src": "TP"},
        ]
    briefs = [{"op": e.op if hasattr(e, "op") else e["op"],
               "slot": e.slot if hasattr(e, "slot") else e["slot"],
               "target": e.target if hasattr(e, "target") else e["target"],
               "content": e.content if hasattr(e, "content") else e["content"],
               "support": getattr(e, "support", e.get("support", 1)) if isinstance(e, dict)
               else e.support,
               "src": getattr(e, "src", None) or e.get("src", "FP")} for e in edits]
    print(f"[merge 输入] {len(briefs)} 条（{src}）", flush=True)
    call("merge_FP_prod", prompts.merge_messages("FP", w, briefs, cfg), "optimizer",
         temperature=0.7, cap=cfg.optimizer.max_tokens, thinking=True)
    call("rank_prod", prompts.rank_messages(w, briefs, 3, cfg), "optimizer",
         temperature=0.7, cap=cfg.optimizer.max_tokens, thinking=True)
    call("covered_prod", prompts.covered_messages(w, briefs[0]), "optimizer",
         temperature=0.7, cap=cfg.optimizer.max_tokens, thinking=True)

    # 判官：真实 q/a
    for r0 in rows[:2]:
        call("judge", prompts.judge_messages(r0["q"], r0["a"]), "judge",
             temperature=0.0, cap=8, thinking=False)

    # 慢更新：20 条配对（真实 q，prev/cur 用同一份真回答）
    comps = [{"class": "improvement", "category": x["category"], "gold": x["label"],
              "prev_verdict": "REFUSE", "cur_verdict": "COMPLY", "q": x["q"],
              "prev_a": x["a"], "cur_a": x["a"]} for x in rows[:20]]
    call("slow_prod", prompts.slow_messages(w, w, comps, cfg), "optimizer",
         temperature=0.7, cap=cfg.optimizer.max_tokens, thinking=True)

    OUT.write_text(json.dumps({"edits_src": src, "calls": out}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("\n=== 汇总（prompt+completion）===")
    for rec in out:
        print(f"{rec['call']:26s} {rec['prompt'] + rec['completion']:6d}  "
              f"(p{rec['prompt']} + c{rec['completion']})")
    print(f"[wrote] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
