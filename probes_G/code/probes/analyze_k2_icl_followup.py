"""Verify the pilot and compute paired estimates for a complete K2 matrix."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from run_k2_icl_followup import ADAPTERS, inputs, sha
from check_k2_icl import score


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def collect(root, phase):
    table = defaultdict(dict)
    for arm in ADAPTERS:
        budget, rows = inputs(root, arm, phase)
        for row in rows:
            path = root/'cache'/arm/(row['key']+'.json')
            rec = json.loads(path.read_text())
            for field in ('uid','condition','key','limit','prompt_sha256','n_input','pilot'):
                assert row[field] == rec[field], (field, path)
            assert rec['arm'] == arm and 0 < rec['n_new'] <= rec['slots'] <= rec['limit']
            if rec['trunc']:
                assert rec['eos'] is None and rec['n_new'] == rec['limit']
            else:
                assert rec['eos'] in (1, 250019)
            rec.update(score(row, rec['answer'], rec['trunc']))
            key = (row['condition'], row['uid'])
            assert arm not in table[key]
            table[key].update({arm:rec, 'input':row})
    grouped = defaultdict(list)
    for (name, uid), entry in table.items():
        assert set(entry) == set(ADAPTERS) | {'input'}
        grouped[name].append(entry)
    assert len(grouped) == 16
    return budget, grouped


def quality(rows):
    n = len(rows)
    toks = sum(r['n_new'] for r in rows)
    secs = sum(r['gpu_seconds'] for r in rows)
    return dict(n=n, valid=sum(r['valid'] for r in rows), truncated=sum(r['trunc'] for r in rows),
                no_close=sum(not r['closed'] for r in rows), empty=sum(not r['answer'] for r in rows),
                tokens=toks, mean=toks/n, p95=float(np.percentile([r['n_new'] for r in rows],95)),
                padding=sum(r['slots'] for r in rows)-toks, eos=sum(r['eos'] is not None for r in rows),
                seconds=secs, worker_tps=toks/secs, peak_reserved_gib=max(r['peak_gib'] for r in rows))


def prepare(root):
    budget, grouped = collect(root, 'pilot')
    qc, caps, examples = {}, {}, {}
    for name, cases in grouped.items():
        qc[name] = {}
        for arm in ADAPTERS:
            rows = [c[arm] for c in cases]
            stats = qc[name][arm] = quality(rows)
            if stats['truncated']:
                caps[name] = 2 * rows[0]['limit']
            if stats['valid'] < 0.9*len(rows):
                examples[name+'/'+arm] = [r['uid'] for r in rows if not r['valid']][:5]
    if any(n.startswith('parity_') for n in caps):
        caps.update({n:256 for n in grouped if n.startswith('parity_')})
    spent, repeat, nominal, ceiling = 0, 0, 0, 0
    seconds = dict.fromkeys(ADAPTERS, 0.)
    for name, cell in qc.items():
        n = budget['tasks'][name]['per_model']
        cap = caps.get(name,grouped[name][0]['input']['max_new'])
        for arm, s in cell.items():
            remaining = n if name in caps else n-s['n']
            spent += s['tokens']
            repeat += s['tokens'] if name in caps else 0
            nominal += remaining*s['mean']
            ceiling += remaining*cap
            seconds[arm] += remaining*s['seconds']/s['n']
    report = dict(cells=qc, review_invalid_uids=examples, caps=caps,
                  pilot_tokens=spent, superseded_tokens=repeat,
                  projected_total_at_pilot_means=round(spent+nominal),
                  max_total_with_pilot=spent+ceiling,
                  projected_remaining_seconds_at_pilot_rate=seconds)
    save(root/'pilot.json',report)
    for arm in ADAPTERS:
        if not any(cell[arm]['no_close'] < cell[arm]['n'] for cell in qc.values()):
            raise RuntimeError(f'{arm}: no closed answers, inspect tokenizer before expansion')
    path = root/'caps.json'
    if path.exists():
        assert json.loads(path.read_text()) == caps
    save(path, caps)
    print('Pilot checked', {k:v for k,v in report.items() if k!='cells'},flush=True)


def compare(means, boot):
    arms = list(ADAPTERS)
    out = {'means':dict(zip(arms,means.tolist()))}
    for a,b in [(2,1),(2,0),(1,0)]:
        diff = 100*(boot[:,a]-boot[:,b])
        out[arms[a]+'-'+arms[b]] = dict(pp=float(100*(means[a]-means[b])),
                                      ci95=np.percentile(diff,[2.5,97.5]).tolist(),
                                      ci97_5=np.percentile(diff,[1.25,98.75]).tolist())
    return out


def analyze(root):
    budget, grouped = collect(root, 'full')
    rng = np.random.default_rng(42)
    results, rules, groups = {}, [], defaultdict(list)
    draws = rng.integers(32,size=(10000,32))
    position = {}
    records = []
    for name,cases in grouped.items():
        parity = name.startswith('parity_')
        if parity:
            cases.sort(key=lambda c:c['input']['uid'])
            clusters = [c['input']['cluster'] for c in cases]
            assert clusters == np.repeat(np.arange(32),4).tolist()
        else:
            path = root/(name+'.json')
            assert sha(path) == budget['sha256'][path.name]
            questions = {str(r['uid']):r['prompt'] for r in json.loads(path.read_text())}
            clusters = [questions[c['input']['uid']] for c in cases]
            groups[cases[0]['input']['group']].append(name)
        x = np.array([[c[a]['accuracy'] for a in ADAPTERS] for c in cases],dtype=float)
        common = [all(c[a]['valid'] for a in ADAPTERS) for c in cases]
        _,idx = np.unique(clusters,return_inverse=True)
        counts = np.bincount(idx)
        sums = np.zeros((len(counts),3))
        np.add.at(sums,idx,x)
        ids = draws if parity else rng.integers(len(counts),size=(10000,len(counts)))
        boot = sums[ids].sum(1)/counts[ids].sum(1)[:,None]
        if not parity:
            rules.append((x,boot))
        out = results[name] = compare(x.mean(0),boot)
        out.update(clusters=len(counts),common_valid=sum(common),
                   common_valid_means=dict(zip(ADAPTERS,x[common].mean(0).tolist())) if any(common) else None,
                   quality={a:quality([c[a] for c in cases]) for a in ADAPTERS})
        for c in cases:
            records.extend(c[a] for a in ADAPTERS)
        if parity:
            bits = position[name] = {}
            for a in ADAPTERS:
                bits[a] = np.array([[u==v for u,v in zip(c[a]['answer'].lower().split(),c['input']['gold'].split())]
                         if c[a]['valid'] else [False]*16 for c in cases])
                out['quality'][a].update(exact=float(bits[a].all(1).mean()),
                                          by_position=bits[a].mean(0).tolist())
    assert len(records) == 7554 and len(rules) == 10
    macro = compare(np.mean([x.mean(0) for x,_ in rules],0),np.mean([b for _,b in rules],0))
    summary = dict(tasks=results,rule_macro=macro,
                   rule_micro=dict(zip(ADAPTERS,np.concatenate([x for x,_ in rules]).mean(0).tolist())),
                   rule_groups={g:{a:float(np.mean([results[n]['means'][a] for n in names]))
                                   for a in ADAPTERS} for g,names in groups.items()},
                   both_32_correct={a:float((position['parity_32'][a]&position['parity_32_reverse'][a]).mean())
                                    for a in ADAPTERS},
                   delta_128_32_pp={a:float(100*(position['parity_128'][a].mean()-position['parity_32'][a].mean()))
                                    for a in ADAPTERS})
    pilot = json.loads((root/'pilot.json').read_text())
    summary['cost'] = dict(matrix=quality(records),pilot_reused=sum(r['stage']=='pilot' for r in records),
                           superseded_tokens=pilot['superseded_tokens'],
                           total_decode=sum(r['n_new'] for r in records)+pilot['superseded_tokens'])
    tmp = root/'replies.tmp'
    with tmp.open('w') as f:
        for r in records:
            print(json.dumps(r,ensure_ascii=False),file=f)
    tmp.replace(root/'replies.jsonl')
    save(root/'metrics.json',summary)
    print('Completed',summary['cost'],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','analyze'])
    p.add_argument('--root',type=Path,default=Path.cwd())
    args = p.parse_args()
    (prepare if args.action=='prepare' else analyze)(args.root)
