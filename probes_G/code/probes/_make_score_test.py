import json, os, shutil
from pathlib import Path
out=Path("experiments/_k2_icl_score_test")
shutil.rmtree(out, ignore_errors=True)
(out/"replies").mkdir(parents=True)
def w(p, rows):
    with p.open("w") as f:
        for r in rows: f.write(json.dumps(r)+"\n")
sym=[]
for cond,mapping,k in [("k0",None,0),("mapA_k5","A",5),("mapA_k20","A",20),("mapB_k5","B",5),("mapB_k20","B",20)]:
    for i,g in enumerate([1,0]):
        if k==0:
            reply="foo" if g==1 else "bar"
        elif mapping=="A":
            reply="foo" if g==1 else "bar"
        else:
            reply="bar" if g==1 else "foo"
        sym.append({"family":"symbolic","task":"sst2_k0" if k==0 else f"sst2_map{mapping}_k{k}","condition":cond,"item_id":f"i{i}","k":k,"mapping":mapping,"gold_label":g,"gold_sym":("foo" if g==1 else "bar"),"reply":reply,"raw_reply":"x","reasoning":"","parse_status":"ok","needs_human":False,"trunc":False,"n_new":10,"n_input_tokens":100,"gen_ok":True,"gen_seconds":1.0})
w(out/"replies/symbolic.jsonl", sym)
bbh=[]
for task in ["snarks","movie_recommendation"]:
    for k in [0,3,5]:
        for i,g in enumerate(["Yes","No"]):
            bbh.append({"family":"bbh","task":f"bbh_{task}_k{k}","condition":f"{task}_k{k}","item_id":f"i{i}","k":k,"bbh_task":task,"gold":g,"reply":g+".","raw_reply":"x","reasoning":"","parse_status":"ok","needs_human":False,"trunc":False,"n_new":10,"n_input_tokens":100,"gen_ok":True,"gen_seconds":1.0})
w(out/"replies/bbh.jsonl", bbh)
print("made",len(sym),len(bbh))
