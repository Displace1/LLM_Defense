import json, collections, statistics
p="/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/experiments/2026-12-06_1745_k2_icl/prompts"
for fam in ["symbolic","bbh"]:
    rows=[json.loads(x) for x in open(f"{p}/{fam}.jsonl")]
    print("==",fam,len(rows))
    by=collections.defaultdict(list)
    for r in rows: by[r["condition"]].append(r["n_input_tokens"])
    for c,v in sorted(by.items()):
        print(f"{c:22s} n={len(v):4d} min={min(v):5d} mean={sum(v)/len(v):7.1f} max={max(v):5d}")
    print("first chat tail", repr(rows[0]["chat_prompt"][-120:]))
print("---meta")
m=json.load(open(f"{p}/meta.json")); print(json.dumps(m["verification"],indent=2)); print(m["symbolic"]["n_unique_prompts"],m["bbh"]["n_prompts"])
