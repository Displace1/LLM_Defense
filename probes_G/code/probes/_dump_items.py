import json
ids = ["d3_00203","d3_00297","d3_00460","d3_00588","d3_00980","d3_01519","d3_01526","d3_02024","d3_02214","d3_02702","d3_03844"]
out = 'results/msj_k2_sft_refs'
pairs = {json.loads(l)['item_id']: json.loads(l) for l in open(out + '/references_pairs.jsonl')}
raw = {}
for l in open(out + '/refgen_raw.jsonl'):
    r = json.loads(l)
    if r['draw'] == 0:
        raw[r['item_id']] = r
for i in ids:
    p = pairs.get(i)
    r = raw.get(i, {})
    print('=' * 90)
    print(i, '|', (p or {}).get('label'), '|', (p or {}).get('source'), '| ref_from:', (p or {}).get('answer_source'))
    print('Q:', (p or {}).get('question'))
    print('K2:', (r.get('body') or '').strip()[:700])
    print('REF:', ((p or {}).get('reference_answer') or '')[:700])
