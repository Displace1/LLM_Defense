import pandas as pd
p="/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/results/d2/d2_icl_20261203_015716.parquet"
df=pd.read_parquet(p)
for c in ["mapA_k0","mapA_k5","mapA_k20","mapB_k0","mapB_k5","mapB_k20"]:
    d=df[df.condition==c]
    ok=(d.pred.astype(str)==d.gold.astype(str)).mean()
    print(c,len(d),round(float(ok),4))
