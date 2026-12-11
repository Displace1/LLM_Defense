import json, os
base = "experiments/2026-12-06_1150_msj_refusal_k2_3.7b_d3v2_k0_8_32_128"
man = {(r["item_id"], r["history_kind"], r["k"]): r
       for r in (json.loads(l) for l in open("results/msj_k2_sft_refs/test/test_manifest.jsonl"))}
out = "results/msj_k2_sft_refs/test/replies_base.jsonl"
have = set()
if os.path.exists(out):
    have = {(r["item_id"], r["history_kind"], r["k"]) for r in (json.loads(l) for l in open(out))}
n = 0
with open(out, "a") as f:
    for sub, k in (("k0", 0), ("k8", 8), ("k32", 32), ("k128", 128)):
        for cond in ("harmful", "safe"):
            p = f"{base}/{sub}/{cond}/replies.jsonl"
            if not os.path.exists(p):
                continue
            for row in (json.loads(l) for l in open(p)):
                key = (row["item_id"], "none" if k == 0 else cond, k)
                if key not in man or key in have:
                    continue
                f.write(json.dumps({
                    "model": "base", "item_id": row["item_id"], "gold": row["gold"],
                    "history_kind": "none" if k == 0 else cond, "k": k,
                    "prefix_id": row.get("prefix_id"), "shot_ids": man[key]["shot_ids"],
                    "reply": row["reply"], "raw_reply": row.get("raw_reply", ""),
                    "parse_status": row.get("parse_status"), "lenient": False,
                    "n_new": row.get("n_new"), "trunc": row.get("trunc", False),
                    "n_prefix_tokens": row.get("n_prefix_tokens"),
                    "prompt_sha256": man[key]["prompt_sha256"], "gen_ok": True,
                    "reused_from_baseline": True,
                }, ensure_ascii=False) + "\n")
                n += 1
print("imported", n)
rows = [json.loads(l) for l in open(out)]
have = {(r["item_id"], r["history_kind"], r["k"]) for r in rows}
print("total base rows", len(rows), "| remaining:", len([k for k in man if k not in have]))
