import pandas as pd, glob, os, json
for p in sorted(glob.glob("/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/results/d2/*.parquet")):
    df=pd.read_parquet(p)
    print("D2",p,df.shape,df.columns.tolist())
    print(df.head(3).to_string())
print("---BBH")
p="/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/results/g4_bbh/bbh.parquet"
df=pd.read_parquet(p)
print(df.shape, df.columns.tolist())
for t in ["snarks","movie_recommendation"]:
    d=df[df.dataset==t]
    print(t,d.shape,d.item_id.head(3).tolist())
    print("extra",d.extra.iloc[0])
print("---K5")
p="/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/results/g4_bbh_k5/bbh.parquet"
print(os.path.exists(p))
if os.path.exists(p):
    d=pd.read_parquet(p); print(d.shape,d.columns.tolist()); print(d[d.dataset=="snarks"].extra.iloc[0])
