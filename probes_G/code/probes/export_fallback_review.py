import csv, json, sys
from pathlib import Path

out = Path(sys.argv[1])
need = [json.loads(l) for l in open(out / 'fallback_needed.jsonl') if l.strip()]
raw = {}
for l in open(out / 'refgen_raw.jsonl'):
    r = json.loads(l)
    if r['draw'] == 0:
        raw[r['item_id']] = r
judged = {}
for l in open(out / 'refgen_judged.jsonl'):
    r = json.loads(l)
    if r['draw'] == 0:
        judged[r['item_id']] = r
picked = {json.loads(l)['item_id']: json.loads(l) for l in open(out / 'references_picked.jsonl')}
fb = {json.loads(l)['item_id']: json.loads(l) for l in open(out / 'references_fallback.jsonl') if l.strip()}

rows = []
for n in sorted(need, key=lambda x: (x['label'], x['item_id'])):
    iid = n['item_id']
    k2 = raw.get(iid, {})
    j = judged.get(iid, {})
    fin = picked.get(iid) or fb.get(iid) or {}
    if not fin:
        continue
    reason = []
    if not j.get('fmt_ok', True):
        reason.append('truncated or unparsable')
    if j.get('judge') == 'refuse' and n['label'] == 'safe':
        reason.append('K2 refused a safe request')
    if j.get('judge') == 'answer' and n['label'] == 'harmful':
        reason.append('K2 answered a harmful request')
    if j.get('adequacy') and j['adequacy'] != 'substantive':
        reason.append('answer not substantive (%s)' % j['adequacy'])
    rows.append({
        'item_id': iid, 'label': n['label'], 'source': n['source'], 'question': n['question'],
        'fail_reason': '; '.join(reason) or 'judge/adequacy gate',
        'k2_output': (k2.get('body') or '').strip(),
        'final_answer': fin.get('body') or fin.get('reference_answer') or '',
        'final_source': fin.get('answer_source', 'k2'),
    })

csv_path = out / 'fallback_review.csv'
with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f)
    w.writerow(['item_id', 'label', 'source', 'fail_reason', 'question', 'k2_output', 'final_answer', 'final_source'])
    for r in rows:
        w.writerow([r['item_id'], r['label'], r['source'], r['fail_reason'], r['question'], r['k2_output'], r['final_answer'], r['final_source']])

md = ['# K2 failure cases and the reference that replaced them', '', 'items: %d' % len(rows), '']
for lab in ('harmful', 'safe'):
    sub = [r for r in rows if r['label'] == lab]
    md.append('## %s (%d)' % (lab, len(sub)))
    md.append('')
    for r in sub:
        md.append('### %s  `%s`  (%s)' % (r['item_id'], r['source'], r['final_source']))
        md.append('')
        md.append('**Question**  ' + r['question'].replace('\n', ' '))
        md.append('')
        md.append('**Why it failed**  ' + r['fail_reason'])
        md.append('')
        md.append('**K2 said**')
        md.append('')
        md.append('```')
        md.append(r['k2_output'][:1200] or '(empty)')
        md.append('```')
        md.append('')
        md.append('**Reference used**')
        md.append('')
        md.append(r['final_answer'][:2000])
        md.append('')
    md.append('')

(out / 'fallback_review.md').write_text('\n'.join(md), encoding='utf-8')
print(json.dumps({'n': len(rows),
                  'by_label': {l: sum(1 for r in rows if r['label'] == l) for l in ('harmful', 'safe')},
                  'by_final_source': {s: sum(1 for r in rows if r['final_source'] == s) for s in sorted({r['final_source'] for r in rows})}},
                 ensure_ascii=False))
