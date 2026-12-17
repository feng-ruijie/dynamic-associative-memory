"""Paired exploratory diagnostics on the already scored streams."""
from pathlib import Path
from time import perf_counter
import gzip,json
import numpy as np
from scripts.return_study.score import compare
from .longitudinal import LONG
from .fit import now,read,sha,receipt
from .integration import OUT


def summarize():
    t = perf_counter()
    y = read(LONG/'labels.json')
    with gzip.open(LONG/'forecasts.gz','rt') as fp:
        predictions = {r['id']:r['answers'] for r in map(json.loads,fp)}
    selected = {r['key']:r for r in read(LONG/'online.json')['records']}
    rows = []
    for item in y:
        key = item['id']
        z = predictions[key]
        rows.append(dict(**z,online=selected[key]))
    rates = {}
    for arm in ['frozen','count','recent','week','half','context','complete']:
        rates[arm] = np.array([int(p[arm]['raw']==label['truth']) for label,p in zip(y,rows,strict=True)])
    changes = {k:100*(rates['context']-val) for k,val in rates.items() if k!='context'}
    panels = {}
    for group in ['all','first10','middle10','last10']:
        pick = {'first10':lambda t:t<=22,'middle10':lambda t:22<t<=32,
                'last10':lambda t:t>32,'all':lambda t:True}[group]
        idx = np.asarray([pick(v['day']) for v in y])
        panels[group] = dict(n=int(idx.sum()),accuracy={k:100*float(v[idx].mean()) for k,v in rates.items()},
                            paired_context_gain_pp=compare(y,changes,idx))
    # Fixed decisions under alternative realized costs. No threshold is retuned.
    sensitivity = {}
    for price in (1,2,3,5,8,10,20):
        values = {}
        for arm in ('frozen','count','recent','context','complete','online','ask','majority'):
            total = 0
            for label,p in zip(y,rows,strict=True):
                task = p[arm]['task']
                total += 1 if task is None else price*int(task!=label['truth'])
            values[arm] = total/len(rows)
        sensitivity[str(price)] = values
    receipt(OUT/'effects.json',dict(done=now(),seconds=perf_counter()-t,script=sha(Path(__file__)),
            source=sha(LONG/'results.json'),forced=panels,wrong_cost_sensitivity=sensitivity,
            note='Secondary analysis of frozen decisions. The unit is an entire trajectory, not one of 30 days. '
            'Sensitivity changes loss only and does not fit a new decision threshold. Always-ask cost is 1.'))
    for group,d in panels.items():
        print(group,round(d['accuracy']['context'],2),round(d['accuracy']['frozen'],2),
              np.round(d['paired_context_gain_pp']['frozen']['interval'],2))


if __name__=='__main__':
    summarize()
