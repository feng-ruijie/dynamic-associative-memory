"""Exploratory decision sensitivity; change costs prospectively without refitting the model."""
import gzip,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .longitudinal import LONG
from .integration import OUT
from .fit import receipt,read,sha,now
from scripts.return_study.score import compare


def main():
    start = perf_counter()
    records = read(LONG/'labels.json')
    results = read(LONG/'results.json')
    assert results['online']==sha(LONG/'online.json') and results['remote']['output']==sha(LONG/'forecasts.gz')
    with gzip.open(LONG/'forecasts.gz','rt') as f:
        baseline = {r['id']:r['answers']['context'] for r in map(json.loads,f)}
    rules = {r['key']:r for r in read(LONG/'online.json')['records']}
    available = np.array([baseline[r['id']]['available'] for r in records])
    scores = np.array([rules[r['id']]['confidence'] for r in records])
    right = np.array([rules[r['id']]['raw']==r['truth'] for r in records])
    n = len(records)
    options = {}
    losses = {}
    for cost in [2,3,4,5,6,8,10,12,15,20]:
        take = available & ((1.-scores)*cost < 1.)
        ok,wrong = take & right,take & ~right
        loss = (~take).astype(float)+cost*wrong
        losses[str(cost)] = loss-1.
        options[str(cost)] = dict(threshold=1-1/cost,answered=int(take.sum()),correct=int(ok.sum()),
                                  wrong=int(wrong.sum()),asks=int((~take).sum()),coverage=float(take.mean()),
                                  accuracy=float(right[take].mean()) if take.any() else None,
                                  cost=float(loss.mean()))
    original = results['panels']['all']['methods']['online']
    assert all(options['5'][name]==original[name] for name in ['wrong','asks','coverage','accuracy'])
    ci = compare(records,losses,np.ones(n,bool))
    receipt(OUT/'tradeoff.json',dict(done=now(),seconds=perf_counter()-start,script=sha(Path(__file__)),
            n=n,source=sha(LONG/'results.json'),cases=options,difference_vs_ask=ci,
            role='Post-hoc sensitivity of online scores, not a threshold search for deployment. '
                 'Correct answer 0, ask 1. Decision changes with the supplied cost of an incorrect guess. '
                 'Confidence is derived from simulated interactions. No real actions or API calls.'))
    for c,d in options.items():
        print(c,d['correct'],d['wrong'],d['asks'],round(d['cost'],4),np.round(ci[c]['interval'],3))


if __name__=='__main__':
    main()
