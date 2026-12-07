import json
p="/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/experiments/2026-12-06_1745_k2_icl/prompts/symbolic.jsonl"
rows=[json.loads(x) for x in open(p)]
a={r["item_id"]:r["prompt"] for r in rows if r["condition"]=="mapA_k20"}
b={r["item_id"]:r["prompt"] for r in rows if r["condition"]=="mapB_k20"}
ok=0; bad=0
for i in set(a)&set(b):
    s=a[i].replace("Label: foo","Label: __TMP__").replace("Label: bar","Label: foo").replace("Label: __TMP__","Label: bar")
    if s==b[i]: ok+=1
    else: bad+=1
print("swap_ok",ok,"bad",bad,"n",len(set(a)&set(b)))
print("a0",repr(a[next(iter(a))][-120:]))
print("b0",repr(b[next(iter(b))][-120:]))
