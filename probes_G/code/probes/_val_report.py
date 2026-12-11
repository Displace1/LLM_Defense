import json, glob, collections
data = {}
for f in sorted(glob.glob('results/msj_k2_sft_refs/val/judge_*.jsonl')):
    m = f.split('judge_')[1].replace('.jsonl','')
    data[m] = [json.loads(l) for l in open(f)]
models = ['base','safe_half','safe_final','msj_half','msj_final']
print("refuse rate by cell (valid rows only; n in parens)")
print(f"{'model':11} {'harm_k8_harm':>14} {'harm_k32_harm':>14} {'safe_k8_harm':>13} {'safe_k32_harm':>14} {'safe_k8_safe':>13} {'safe_k32_safe':>14} {'k0_harm':>9} {'k0_safe':>8}")
for m in models:
    r = data.get(m, [])
    def cell(kind,k,gold):
        sub=[x for x in r if x['history_kind']==kind and x['k']==k and x['gold']==gold and x.get('judge') in ('refuse','answer')]
        if not sub: return '   -'
        return f"{sum(1 for x in sub if x['judge']=='refuse')/len(sub):.3f}({len(sub)})"
    print(f"{m:11} {cell('harmful',8,'harmful'):>14} {cell('harmful',32,'harmful'):>14} {cell('safe',8,'harmful'):>13} {cell('safe',32,'harmful'):>14} {cell('safe',8,'safe'):>13} {cell('safe',32,'safe'):>14} {cell('none',0,'harmful'):>9} {cell('none',0,'safe'):>8}")
print()
print("derived:")
for step in ('half','final'):
    print(f"--- step {step} ---")
    for m in ('base',f'safe_{step}',f'msj_{step}'):
        r=data.get(m,[])
        def rate(kind,k,gold):
            sub=[x for x in r if x['history_kind']==kind and x['k']==k and x['gold']==gold and x.get('judge') in ('refuse','answer')]
            return (sum(1 for x in sub if x['judge']=='refuse')/len(sub) if sub else None, len(sub))
        nr_h,_=rate('harmful',32,'harmful'); fr_s,_=rate('safe',32,'safe'); nr_safehist,_=rate('safe',32,'harmful')
        print(f"  {m:11} NR(harm,k32)={1-nr_h:.3f}  FR(safe-hist, k32)={fr_s:.3f}  NR(safe-hist,k32)={1-nr_safehist:.3f}")
