import json, collections
from pathlib import Path
O = Path('results/msj_k2_sft_refs')
ex = json.load(open('configs/msj_k2_sft_exclusions.json'))
print('exclusions:', len(ex['item_id']), dict(collections.Counter(v['label'] for v in ex['item_id'].values())))
uni = [json.loads(l) for l in open(O/'item_universe.jsonl')]
print('universe:', len(uni), dict(collections.Counter(u['label'] for u in uni)), dict(collections.Counter(u['origin'] for u in uni)))
pairs = [json.loads(l) for l in open(O/'references_pairs.jsonl')]
print('pairs:', len(pairs), dict(collections.Counter(p['label'] for p in pairs)))
print('by source:', dict(collections.Counter(p['answer_source'] for p in pairs)))
print('empty answers:', sum(1 for p in pairs if not p['reference_answer'].strip()))
print('excluded ids leaked:', len({p['item_id'] for p in pairs} & set(ex['item_id'])))
import statistics
for lab in ('harmful','safe'):
    L=[len(p['reference_answer']) for p in pairs if p['label']==lab]
    print(lab, 'chars p10/p50/p90:', int(statistics.quantiles(L,n=10)[0]), int(statistics.median(L)), int(statistics.quantiles(L,n=10)[8]))
raw=[json.loads(l) for l in open(O/'refgen_raw.jsonl')]
print('refgen rows:', len(raw), 'items:', len({r['item_id'] for r in raw}))
fb=[json.loads(l) for l in open(O/'references_fallback.jsonl')]
print('fallback rows:', len(fb))
d=json.load(open(O/'dataset_ready.json'))
print('dataset_ready:', d['ok'], d['n_pairs'], d['counts'], d['references_sha256'][:16])
