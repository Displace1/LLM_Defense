import json, collections
fb='results/msj_k2_sft_refs/references_fallback.jsonl'
rows=[json.loads(l) for l in open(fb) if l.strip()]
print('fallback rows:', len(rows), dict(collections.Counter(r.get('answer_source') for r in rows)))
print('with question:', sum(1 for r in rows if r.get('question')))
d=json.load(open('results/msj_k2_sft_refs/dataset_ready.json'))
print('dataset_ready:', d['ok'], 'n_pairs', d['n_pairs'], 'missing', d['n_missing'])
p=[json.loads(l) for l in open('results/msj_k2_sft_refs/references_pairs.jsonl')]
print('pairs:', len(p), dict(collections.Counter(x['label'] for x in p)))