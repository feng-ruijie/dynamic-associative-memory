"""Verify stream forecasts, then score and update only on observed daily choices."""
from pathlib import Path
from time import perf_counter
from itertools import groupby
import gzip,json,sys
import numpy as np

from associative_memory import confirmation
from .infer_stream import forecast
from .fit import now, receipt, sha, read
from .longitudinal import LONG
from scripts.return_study.score import compare

LOCK = '6fb6f4d4377d4e638482ac489a91df4d1b0e3ad499869c3ef4b1cd7dcc8a625e'


def local():
    t = perf_counter()
    assert sha(LONG/'lock.json')==LOCK
    spec = read(LONG/'lock.json')
    assert sha(LONG/'prefixes.gz')==spec['inputs']['prefixes.gz']
    assert sha(LONG/'models.json')==spec['inputs']['models.json']
    models = read(LONG/'models.json')
    with gzip.open(LONG/'prefixes.gz','rt') as src,gzip.open(LONG/'local.gz','xt') as out:
        for i,line in enumerate(src):
            item = forecast(json.loads(line),models,spec['warm'])
            out.write(json.dumps(item,separators=(',',':'))+'\n')
            if i%3000==0:
                print(i,round(perf_counter()-t,1),flush=True)
    receipt(LONG/'local.json',dict(done=now(),seconds=perf_counter()-t,script=sha(Path(__file__)),
            lock=LOCK,output=sha(LONG/'local.gz')))


def main():
    begin = perf_counter()
    lock = read(LONG/'lock.json')
    final = read(LONG/'done.json')
    assert sha(LONG/'lock.json')==LOCK==final['lock']
    assert sha(LONG/'forecasts.gz')==final['output'] and (LONG/'run.exit').read_text().strip()=='0'
    assert sha(LONG/'local.gz')==read(LONG/'local.json')['output']
    assert sha(LONG/'labels.json')==lock['labels']
    jobs = {}
    err = 0.
    with gzip.open(LONG/'forecasts.gz','rt') as remote,gzip.open(LONG/'local.gz','rt') as offline:
        for a,b in zip(remote,offline,strict=True):
            x,y = json.loads(a),json.loads(b)
            assert x['id']==y['id'] and x['id'] not in jobs
            for k,v in x['answers'].items():
                alt = y['answers'][k]
                assert all(alt[field]==z for field,z in v.items() if field!='confidence')
                err = max(err,abs(v.get('confidence',0.)-alt.get('confidence',0.)))
            jobs[x['id']] = x['answers']
    assert err<1.e-12 and len(jobs)==lock['n']
    labels = read(LONG/'labels.json')
    updated = []
    for profile,batch in groupby(labels,key=lambda r:r['cluster']):
        tracker = confirmation.ConfirmationHistory()
        for label in batch:
            trial = jobs[label['id']]
            base = trial['context']
            p = tracker.confidence(label['day'],base['confidence'])
            pick = base['raw'] if p>.8 and base['available'] else None
            trial['online'] = dict(raw=base['raw'],task=pick,confidence=p)
            updated.append(dict(key=label['id'],**trial['online']))
            tracker.confirm(label['day'],base['confidence'],predicted=base['raw'],observed=label['truth'])
    receipt(LONG/'online.json',dict(records=updated))
    reports = {}
    for condition in ['all',*lock['regimes'],'early','late']:
        if condition in ('early','late'):
            group = [r for r in labels if (r['day']<=27)==(condition=='early')]
        else:
            group = [r for r in labels if condition=='all' or r['kind']==condition]
        panel,charges = {},{}
        for arm in jobs[group[0]['id']]:
            guesses = [jobs[r['id']][arm] for r in group]
            ask = np.asarray([r['task'] is None for r in guesses])
            right = np.asarray([r['task']==y['truth'] for r,y in zip(guesses,group)])
            wrong = ~ask & ~right
            cost = ask.astype(float)+5.*wrong
            charges[arm]=cost
            summary = dict(n=len(group),right=int(right.sum()),wrong=int(wrong.sum()),asks=int(ask.sum()),
                           mean_cost=float(cost.mean()),coverage=float((~ask).mean()),
                           accuracy=float(right.sum()/(~ask).sum()) if (~ask).any() else None)
            if 'raw' in guesses[0]:
                hit = np.asarray([r['raw']==y['truth'] for r,y in zip(guesses,group)])
                scores = np.asarray([r['confidence'] for r in guesses])
                summary.update(forced=int(hit.sum()),brier=float(np.mean((scores-hit)**2)))
            panel[arm] = summary
        diffs = {'context-'+k:charges['context']-v for k,v in charges.items() if k!='context'}
        ci = compare(group,diffs,np.ones(len(group),bool))
        reports[condition]=dict(methods=panel,paired_cost=ci)
        print(condition,len(group),*(round(panel[k]['mean_cost'],3) for k in
                                     ('frozen','half','week','context','complete','online')))
    receipt(LONG/'results.json',dict(done=now(),seconds=perf_counter()-begin,script=sha(Path(__file__)),
        lock=LOCK,parity=True,max_absolute_error=err,remote=final,panels=reports,
        online=sha(LONG/'online.json'),calibrator=sha(Path(confirmation.__file__))))


if __name__=='__main__':
    assert __debug__
    if '--local' in sys.argv:
        local()
    else:
        main()
