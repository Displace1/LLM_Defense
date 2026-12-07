import json, collections
p="/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/experiments/2026-12-06_1745_k2_icl/prompts/symbolic.jsonl"
rows=[json.loads(x) for x in open(p)]
by=collections.defaultdict(list)
for r in rows: by[r["condition"]].append(r["n_input_tokens"])
for c,v in sorted(by.items()): print(c,len(v),min(v),sum(v)/len(v),max(v))
r=[x for x in rows if x["condition"]=="mapA_k20"][0]
print("=== chat tail ===",repr(r["chat_prompt"][-300:]))
print("=== chat head ===",repr(r["chat_prompt"][:500]))
