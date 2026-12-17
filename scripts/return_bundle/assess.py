"""Audit rollout outcomes, policy costs, uncertainty, coverage, and forecast calibration."""
from pathlib import Path
from time import perf_counter
import gzip,json,sys
import numpy as np
from .confidence import DEST
from .fit import sha, now, read, receipt
from .infer_confidence import calculate
from scripts.return_study.score import compare

LOCK = 'ce411614c99ec960905beed5b9b509d2d85edbd079ca1604db0435d35a4d60d6'


def recompute():
    start = perf_counter()
    assert sha(DEST/'lock.json')==LOCK
    spec = read(DEST/'lock.json')
    models = read(DEST/'models.json')
    for f in ['models.json','requests.gz']:
        assert sha(DEST/f)==spec['inputs'][f]
    assert sha(Path(__file__).with_name('infer_confidence.py'))==spec['inputs']['infer_confidence.py']
    with gzip.open(DEST/'requests.gz','rt') as stream,gzip.open(DEST/'local.gz','xt') as out:
        for i,line in enumerate(stream):
            row = calculate(json.loads(line),models,spec['wrong_cost'])
            out.write(json.dumps(row,separators=(',',':'))+'\n')
            if i%3000==0:
                print(i,round(perf_counter()-start,2),flush=True)
    receipt(DEST/'local.json',dict(seconds=perf_counter()-start,done=now(),output=sha(DEST/'local.gz'),
            script=sha(Path(__file__)),lock=LOCK))


def evaluate():
    start = perf_counter()
    spec = read(DEST/'lock.json')
    final = read(DEST/'done.json')
    assert sha(DEST/'lock.json')==LOCK==final['lock'] and sha(DEST/'forecasts.gz')==final['output']
    assert sha(DEST/'labels.json')==spec['labels']
    assert read(DEST/'local.json')['output']==sha(DEST/'local.gz')
    assert (DEST/'run.exit').read_text().strip()=='0'
    results = {}
    error = 0.
    with gzip.open(DEST/'local.gz','rt') as local,gzip.open(DEST/'forecasts.gz','rt') as remote:
        for left,right in zip(local,remote,strict=True):
            a,b=json.loads(left),json.loads(right)
            assert all(a[k]==b[k] for k in ('id','policies','forced')) and a['id'] not in results
            error=max(error,max(abs(a['confidence'][k]-v) for k,v in b['confidence'].items()))
            results[b['id']]=b
    assert error<1e-12 and len(results)==spec['n']
    labels = read(DEST/'labels.json')
    assert set(results)=={r['id'] for r in labels}
    panels = {}
    for group in ('all',*spec['regimes']):
        sample = [r for r in labels if group=='all' or r['kind']==group]
        panel = {}
        cost = {}
        for key in results[sample[0]['id']]['policies']:
            jobs = [results[r['id']] for r in sample]
            guesses = [job['policies'][key] for job in jobs]
            ask = np.asarray([z is None for z in guesses])
            yes = np.asarray([r['target']==task for r,task in zip(sample,guesses)])
            wrong = ~ask & ~yes
            cost[key] = spec['wrong_cost']*wrong.astype(int)+spec['ask_cost']*ask.astype(int)
            d = dict(right=int(yes.sum()),wrong=int(wrong.sum()),asks=int(ask.sum()),
                     coverage=float((~ask).mean()),cost=float(cost[key].mean()),
                     selective=float(yes.sum()/max((~ask).sum(),1)) if (~ask).any() else None)
            if key in jobs[0]['forced']:
                p = np.asarray([j['confidence'][key] for j in jobs])
                hit = np.asarray([r['target']==j['forced'][key] for r,j in zip(sample,jobs)])
                d.update(forced=int(hit.sum()),brier=float(np.mean((p-hit)**2)),mean_confidence=float(p.mean()))
            panel[key] = d
        intervals = compare(sample,{k:cost['complete']-v for k,v in cost.items() if k!='complete'},
                            np.ones(len(sample),bool))
        panels[group] = dict(n=len(sample),methods=panel,paired_cost=intervals)
        print(group,len(sample),*[round(panel[k]['cost'],3) for k in
                          ('original','transient','count','recent','context','complete')],
              panel['complete']['right'],panel['complete']['wrong'],flush=True)
    receipt(DEST/'summary.json',dict(done=now(),seconds=perf_counter()-start,script=sha(Path(__file__)),
         remote=final,lock=LOCK,all_choices_match=True,max_confidence_difference=error,panels=panels))


if __name__=='__main__':
    assert __debug__
    if '--local' in sys.argv:
        recompute()
    else:
        evaluate()
