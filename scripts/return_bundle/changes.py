"""Post-hoc dose retest plus locked holdout under variable disruption."""
from pathlib import Path
from time import perf_counter
import json,gzip,sys
import numpy as np
from associative_memory import episode_change as ec
from . import dose
from .infer_change import forecast
from .draw import OUT, POLICY
from .fit import RUN, read, now, sha, receipt
from scripts.return_study.score import compare

LOCK = '769b0260ad311b80b8ca68f45c2b5618474620bdef28512c02156165c56c89ce'


def rerun():
    begin = perf_counter()
    origin = RUN/'dose/rows.jsonl'
    dest = RUN/'dose/reanalysis.jsonl'
    assert read(RUN/'dose/summary.json')['raw']==sha(origin)
    scores = {str(level):dict(n=0,correct=0,wrong=0,asked=0,mass=0.,change=0.,noise=0.) for level in dose.LEVELS}
    with origin.open() as inp, dest.open('x',encoding='utf8',newline='\n') as out:
        for line in inp:
            prior = json.loads(line)
            seed,world,level = (prior[k] for k in ('seed','world','level'))
            h,q,y = dose.make(seed,world,level)
            trial = ec.infer('abc',h,*q,**POLICY)
            counterpart = ec.infer('abc',h,*q,**dict(POLICY,noise=0.))
            assert counterpart.task==prior['selected']['local'] and all(
                abs(value-counterpart.masses[k])<1.e-9 for k,value in prior['masses'].items())
            metrics = scores[str(level)]
            metrics['correct'] += int(trial.task==y)
            metrics['wrong'] += int(trial.task is not None and trial.task!=y)
            metrics['asked'] += int(trial.task is None)
            metrics['n'] += 1
            metrics['mass'] += trial.masses[y]
            metrics['change'] += trial.regimes['change']
            metrics['noise'] += trial.regimes['transient']
            out.write(json.dumps(dict(seed=seed,world=world,level=level,chosen=trial.task,
                            masses=trial.masses,p=trial.regimes),separators=(',',':'))+'\n')
    for level,r in scores.items():
        for k in ('mass','change','noise'):
            r[k] /= r['n']
        print(level,r['correct'],r['wrong'],round(r['mass'],3),flush=True)
    receipt(RUN/'dose/posthoc.json',dict(done=now(),seconds=perf_counter()-begin,
        note='Diagnostic retest after seeing base dose failure. Not new confirmation.',
        script=sha(Path(__file__)),engine=sha(Path(ec.__file__)),output=sha(dest),scores=scores))


def evaluate():
    start = perf_counter()
    lock = read(OUT/'lock.json')
    result = read(OUT/'done.json')
    assert sha(OUT/'lock.json')==result['lock']==LOCK
    assert result['output']==sha(OUT/'decisions.gz')
    assert lock['labels']==sha(OUT/'labels.json')
    assert (OUT/'run.exit').read_text().strip()=='0'
    assert lock['inputs']['events.gz']==sha(OUT/'events.gz')
    assert lock['inputs']['episode_change.py']==sha(Path(ec.__file__))
    assert lock['inputs']['infer_change.py']==sha(Path(__file__).with_name('infer_change.py'))
    choices = {}
    largest = 0.
    with gzip.open(OUT/'events.gz','rt') as logs, gzip.open(OUT/'decisions.gz','rt') as predictions:
        for source,line in zip(logs,predictions,strict=True):
            row = json.loads(line)
            local = forecast(json.loads(source),lock['policy'])
            assert row['id']==local['id'] and row['id'] not in choices
            assert row['predictions']==local['predictions']
            for key in ('posterior','regimes','prior_regimes'):
                assert row[key].keys()==local[key].keys()
                largest = max(largest,max((abs(value-local[key][k]) for k,value in row[key].items()),default=0.))
                assert largest<1e-12
            choices[row['id']]=row
    labels = read(OUT/'labels.json')
    assert set(choices)=={r['id'] for r in labels} and len(choices)==len(labels)==result['n']
    for row in labels:
        row['cluster'] = row['profile']
    reports = {}
    for category in ['all',*lock['regimes']]:
        part = [r for r in labels if category=='all' or r['regime']==category]
        methods, cost = {},{}
        for key in lock['controls']:
            y = [r['task'] for r in part]
            picked = [choices[r['id']]['predictions'][key] for r in part]
            wrong = np.array([int(p is not None and p!=t) for p,t in zip(picked,y)])
            missed = np.array([int(p is None and t is not None) for p,t in zip(picked,y)])
            cost[key] = wrong*5+missed
            methods[key] = dict(right=len(part)-int((missed+wrong).sum()),wrong=int(wrong.sum()),
                excess_clarify=int(missed.sum()),mean_cost=float(cost[key].mean()))
        delta = {k:cost['transient']-v for k,v in cost.items() if k!='transient'}
        ci = compare(part,delta,np.ones(len(part),bool))
        reports[category]=dict(n=len(part),methods=methods,paired_cost_change=ci)
        print(category,*(round(methods[k]['mean_cost'],3) for k in lock['controls']),
              methods['transient']['wrong'], np.round(ci['before']['interval'],3))
    receipt(OUT/'summary.json',dict(done=now(),seconds=perf_counter()-start,scores=reports,
        remote=result,script=sha(Path(__file__)),sha256_lock=LOCK,all_predictions_match=True,
        max_abs_float_difference=largest,
        note='The initial cross-platform bitwise posterior comparison failed at machine precision. '
             'Require identical choices for all arms and absolute posterior differences below 1e-12.'))


if __name__=='__main__':
    assert __debug__
    if '--diagnostic' in sys.argv:
        rerun()
    else:
        evaluate()
