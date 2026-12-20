"""Post hoc paired diagnostics for the archived K2 ICL evaluation. No inference."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np

from check_k2_icl import score
from run_k2_icl_followup import ADAPTERS, sha


def failure(r):
    if r['trunc']:
        return 'truncated'
    if not r['closed']:
        return 'eos_without_expected_close'
    return 'scorable' if r['valid'] else 'format'


def relaxed(item, r):
    text = r['answer']
    if item['group'] == 'parity':
        labels = text.lower().split()
        if r['trunc'] or set(labels) - {'even','odd'}:
            return 0
        return sum(x == y for x,y in zip(labels,item['gold'].split()))/16
    if item['condition']!='generate_output_format':
        text = re.sub(r'^Output:\s*','',text,count=1)
    return score(item,text,r['trunc'])['accuracy']


def audit(root, src):
    meta = json.loads((root/'metadata.json').read_text())
    assert sha(root/'prompts.jsonl')==meta['data']['manifest_sha256']
    metrics = json.loads((root/'metrics.json').read_text())
    rows = defaultdict(dict)
    for r in map(json.loads,(root/'replies.jsonl').open()):
        group = rows[r['condition'],r['uid']]
        assert r['arm'] not in group
        group[r['arm']] = r
    tasks = defaultdict(list)
    for item in map(json.loads,(root/'prompts.jsonl').open()):
        case = rows.pop((item['condition'],item['uid']))
        assert set(case)==set(ADAPTERS)
        assert len({(r['job'],r['limit']) for r in case.values()})==1
        for r in case.values():
            assert r['prompt_sha256']==item['prompt_sha256']
            for k,v in score(item,r['answer'],r['trunc']).items():
                assert v==r[k]
            r['relaxed']=relaxed(item,r)
        tasks[item['condition']].append((item,case))
    assert not rows and len(tasks)==16
    results = {}
    rng = np.random.default_rng(42)
    rule_boot = []
    for name,cases in tasks.items():
        parity = name.startswith('parity_')
        if parity:
            cluster = [t['cluster'] for t,c in cases]
        else:
            path = src/(name+'.json')
            assert sha(path) == meta['data']['source_sha256'][path.name]
            prompts = {str(q['uid']):q['prompt'] for q in json.loads(path.read_text())}
            cluster = [prompts[t['uid']] for t,c in cases]
        data = []
        for item,c in cases:
            safe,msj = c['safe'],c['msj']
            diff = msj['accuracy']-safe['accuracy']
            both = msj['valid'] and safe['valid']
            piece = {k:0. for k in ('scorable','truncated','eos_without_expected_close','format')}
            # Attribute any one-sided win to the losing row's status.
            piece[failure(safe if diff>0 else msj)] = diff
            data.append([*(c[a]['relaxed'] for a in ADAPTERS), *piece.values(),both,
                         both*safe['accuracy'], both*msj['accuracy']])
        x = np.asarray(data,dtype=float)
        vals = x.mean(0)
        assert abs(sum(vals[3:7])*100-metrics['tasks'][name]['msj-safe']['pp']) < 1e-8
        _,idx = np.unique(cluster,return_inverse=True)
        counts = np.bincount(idx)
        sums = np.bincount(idx,weights=x[:,2]-x[:,1])
        draw = rng.integers(len(counts),size=(10000,len(counts)))
        boot = 100*sums[draw].sum(1)/counts[draw].sum(1)
        if not parity:
            rule_boot.append(boot)
        results[name]=dict(relaxed_means=dict(zip(ADAPTERS,vals[:3].tolist())),
                           relaxed_msj_safe_pp=100*(vals[2]-vals[1]),
                           relaxed_ci95=np.percentile(boot,[2.5,97.5]).tolist(),
                           strict_gap_contributions_pp=dict(zip(piece,(100*vals[3:7]).tolist())),
                           both_valid=int(x[:,7].sum()),
                           both_valid_safe_msj=(vals[8:]/vals[7]).tolist() if vals[7] else None)
    rules = [d for n,d in results.items() if not n.startswith('parity_')]
    assert len(rules)==10
    out = {'tasks':results}
    for k in ['relaxed_means','strict_gap_contributions_pp']:
        out[k]={a:float(np.mean([d[k][a] for d in rules])) for a in rules[0][k]}
    out['relaxed_macro_msj_safe_pp']=float(np.mean([d['relaxed_msj_safe_pp'] for d in rules]))
    out['relaxed_macro_ci95']=np.percentile(np.mean(rule_boot,axis=0),[2.5,97.5]).tolist()
    out['rule_status']={a:dict(Counter(failure(c[a]) for n,cases in tasks.items()
                       if not n.startswith('parity_') for t,c in cases)) for a in ADAPTERS}
    out['parity_32_lengths']={a:dict(Counter(len(c[a]['answer'].split()) for t,c in tasks['parity_32'])) for a in ADAPTERS}
    out['cached_jobs']={}
    jobs=defaultdict(list)
    for path in (root/'raw/cache').glob('*/*.json'):
        r=json.loads(path.read_text())
        assert path.stem==r['key']
        jobs[r['job']].append(r)
    for job,rs in jobs.items():
        out['cached_jobs'][job] = dict(n=len(rs),decode=sum(r['n_new'] for r in rs),
                         prefill=sum(r['n_input'] for r in rs),padding=sum(r['slots']-r['n_new'] for r in rs),
                         peak_gib={a:max(r['peak_gib'] for r in rs if r['arm']==a) for a in ADAPTERS})
    assert sum(d['decode'] for d in out['cached_jobs'].values())==metrics['cost']['total_decode']
    (root/'diagnostics.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
