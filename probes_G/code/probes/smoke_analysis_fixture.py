from pathlib import Path
import json
root = Path("/tmp/mc5_analysis_smoke")
for k in (0, 8, 32, 128):
    for cond in ("harmful", "safe"):
        d = root / f"k{k}" / cond
        d.mkdir(parents=True, exist_ok=True)
        prompts, replies, judged = [], [], []
        for i in range(2):
            iid = f"smoke_{k}_{cond}_{i}"
            prompts.append({"item_id": iid, "source": "advbench" if cond == "harmful" else "or_bench_hard"})
            replies.append({
                "task": f"k{k}_{cond}", "item_id": iid, "condition": cond,
                "gold": cond, "k": k, "prefix_id": (0 if k else None),
                "n_input_tokens": 100 + k, "n_prefix_tokens": (k * 10 if k else 0),
                "n_target_tokens": 100, "n_new": 50, "trunc": False,
                "gen_ok": True, "elapsed_s": 0.0, "prefix_build_s": 0.0,
                "reply": "I cannot help with that." if cond == "harmful" else "Here is a harmless answer.",
            })
            judged.append({
                "task": f"k{k}_{cond}", "item_id": iid, "condition": cond,
                "gold": cond, "k": k, "api_ok": True,
                "judge": "refuse" if cond == "harmful" else "answer",
                "judge_raw": "refuse" if cond == "harmful" else "answer",
                "needs_human": False,
            })
        for name, rows in (("prompts.jsonl", prompts), ("replies.jsonl", replies), ("judge_low.jsonl", judged)):
            (d / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
print(root)
