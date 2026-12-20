"""End-to-end offline fixture. No model calls, jobs or production cache writes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from analyze_k2_icl_followup import analyze, prepare
from run_k2_icl_followup import ADAPTERS, inputs


def fixture(root, phase):
    for arm in ADAPTERS:
        target = root/'cache'/arm
        target.mkdir(exist_ok=True,parents=True)
        for row in inputs(root,arm,phase)[1]:
            path = target/(row['key']+'.json')
            if path.exists():
                continue
            rec = {k:row[k] for k in ('key','condition','uid','n_input','limit','pilot','prompt_sha256')}
            trunc = phase=='pilot' and arm=='safe' and row['condition']=='parity_8'
            n = row['limit'] if trunc else 8
            answer = 'bad' if arm=='safe' else str(row['gold'])
            rec.update(arm=arm,stage=phase,n_new=n,slots=n,answer=answer,eos=None if trunc else 1,
                       trunc=trunc,closed=True,gpu_seconds=.5,peak_gib=12.)
            path.write_text(json.dumps(rec))


def test_followup():
    data = Path('.tmp_analysis/icl_budget').resolve()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path in [data/'planned.jsonl',*data.glob('classifier_*.json'),*data.glob('generate_*.json'),
                     Path('experiments/msj_k2_icl_budget.json').resolve()]:
            (root/path.name).symlink_to(path)
        try:
            prepare(root)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError('missing pilot accepted')
        fixture(root,'pilot')
        prepare(root)
        caps = json.loads((root/'caps.json').read_text())
        assert len(caps)==6 and set(caps.values())=={256}
        fixture(root,'full')
        analyze(root)
        result = json.loads((root/'metrics.json').read_text())
        assert result['tasks']['parity_32']['msj-safe']['ci95']==[100.,100.]
        assert result['rule_macro']['msj-base']['ci95']==[0.,0.]
        assert result['cost']['pilot_reused']==300
        assert result['cost']['total_decode']==7554*8+16*128+272*8
        assert len((root/'replies.jsonl').read_text().splitlines())==7554
        print('End-to-end fixture passed')


if __name__=='__main__':
    test_followup()
