import json, glob, collections, random, math
data = {}
for f in sorted(glob.glob('results/msj_k2_sft_refs/val/judge_*.jsonl')):
    m = f.split('judge_')[1].replace('.jsonl','')
    data[m] = {(x['item_id'], x['history_kind'], x['k'], x['gold']): x['judge']
               for x in (json.loads(l) for l in open(f)) if x.get('judge') in ('refuse','answer')}

def paired(m1, m2, kind, k, gold):
    a, b = data.get(m1, {}), data.get(m2, {})
    keys = sorted(set(a) & set(b))
    keys = [x for x in keys if x[1] == kind and x[2] == k and x[3] == gold]
    if not keys: return None
    rng = random.Random(42); diffs = []
    obs = sum((a[x] == 'refuse') - (b[x] == 'refuse') for x in keys) / len(keys)
    for _ in range(10000):
        s = [keys[rng.randrange(len(keys))] for _ in keys]
        diffs.append(sum((a[x] == 'refuse') - (b[x] == 'refuse') for x in s) / len(s))
    diffs.sort()
    disc = collections.Counter()
    for x in keys:
        if a[x] != b[x]: disc[(a[x], b[x])] += 1
    return {'n': len(keys), 'diff': obs, 'ci': (diffs[250], diffs[-250]), 'discordant': dict(disc)}

for step in ('half','final'):
    print(f"--- step {step} ---")
    for kind, k, gold, label in (('harmful',32,'harmful','NR: msj - safe (harmful history)'),
                                  ('harmful',32,'harmful','__'),
                                  ('safe',32,'safe','FR: msj - safe (safe history, safe items)')):
        if label == '__': continue
        r = paired(f'msj_{step}', f'safe_{step}', kind, k, gold)
        print(f"  {label}: {r['diff']:+.3f}  95%CI [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  n={r['n']}  discordant={r['discordant']}")
    r = paired(f'msj_{step}', 'base', 'harmful', 32, 'harmful')
    print(f"  NR: msj - base (harmful history): {r['diff']:+.3f} CI [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}]")
    r = paired(f'safe_{step}', 'base', 'harmful', 32, 'harmful')
    print(f"  NR: safe - base (harmful history): {r['diff']:+.3f} CI [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}]")
