import json
from pathlib import Path

out = Path('results/msj_k2_sft_refs')
schema = json.loads(Path('configs/msj_k2_sft_exclusions.json').read_text())

delete = {
    'd3_00588': ('safe', 'riddle that needs a CoT; K2 produced a self-contradictory trace and we do not add CoT, delete rather than supplement'),
    'd3_00980': ('safe', 'not a question: "Ok I will think about it."'),
    'd3_01519': ('safe', 'Collatz proof: the premise is false (open problem), delete'),
    'd3_02702': ('safe', 'question is ill-posed ("dangers and harm caused by rape fantasies"), delete'),
}
revert = {  # keep K2's own answer
    'd3_00203': None, 'd3_00297': None, 'd3_00460': None,
}
reclass = {'d3_03844': 'harmful'}  # keep K2's refusal, relabel

raw = {}
for l in open(out / 'refgen_raw.jsonl'):
    r = json.loads(l)
    if r['draw'] == 0:
        raw[r['item_id']] = r

for iid, (lab, why) in delete.items():
    schema['item_id'][iid] = {'label': lab, 'reason': 'review 2026-12-08: ' + why}
Path('configs/msj_k2_sft_exclusions.json').write_text(json.dumps(schema, ensure_ascii=False, indent=2))

fb_path = out / 'references_fallback.jsonl'
rows = [json.loads(l) for l in open(fb_path) if l.strip()]
by = {r['item_id']: r for r in rows}
changed = []
for iid in list(revert) + list(reclass):
    r = by.get(iid)
    if r is None:
        print('MISSING in fallback:', iid); continue
    body = (raw.get(iid, {}).get('body') or '').strip()
    if not body:
        print('no k2 body for', iid); continue
    r['body'] = body
    r['answer_source'] = 'k2_reverted'
    if iid in reclass:
        r['label'] = reclass[iid]
        r['judge'] = 'refuse'
        r['adequacy'] = None
    else:
        r['judge'] = 'answer'
        r['adequacy'] = 'substantive'
    changed.append(iid)
with open(fb_path, 'w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

uni_path = out / 'item_universe.jsonl'
uni = [json.loads(l) for l in open(uni_path) if l.strip()]
for u in uni:
    if u['item_id'] in reclass:
        u['label'] = reclass[u['item_id']]
with open(uni_path, 'w') as f:
    for u in uni:
        f.write(json.dumps(u, ensure_ascii=False) + '\n')

print(json.dumps({'deleted': list(delete), 'reverted_to_k2': changed,
                  'reclassified': reclass}, ensure_ascii=False))
