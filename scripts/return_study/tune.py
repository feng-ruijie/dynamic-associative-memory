"""Treat the first counterfactual study as development for a subsequent policy."""
from pathlib import Path
from time import perf_counter
from dataclasses import asdict
from collections import Counter
from itertools import product
from associative_memory import context_binding as cb, task_resume
from .paths import RUN, now, read, save, sha
from .worlds import OUT

TARGET = RUN/'binding'
TARGET.mkdir(exist_ok=True)


def fit():
    start = perf_counter()
    study = []
    for item,label in zip(read(OUT/'input.json'),read(OUT/'labels.json'),strict=True):
        assert item['key']==label['key']
        q = item['request']
        stream = sorted(item['events'],key=lambda e:e['time'])
        tasks,_,history = task_resume._replay(stream,q['project'])
        study.append((item['key'],tasks,history,q,label))
    curve = []
    record = {}
    for prior,drift in product((.1,.25,.5,1.),(0.,.01,.05,.20,.5)):
        posteriors = {}
        for key,tasks,h,q,label in study:
            posteriors[key] = cb.bind(tasks,h,q['active_view'],q['context'],prior=prior,drift=drift,threshold=.5)
        record[str((prior,drift))] = {key:asdict(a) for key,a in posteriors.items()}
        for threshold in (.55,.6,.65,.7,.75,.8,.85):
            scores = Counter()
            for key,tasks,h,q,label in study:
                forecast = posteriors[key]
                chosen = forecast.task if max(forecast.masses.values(),default=0.)>=threshold else None
                y = label['truth'].get('task')
                scores['correct' if chosen==y else 'wrong' if chosen else 'missed'] += 1
            curve.append(dict(options=dict(prior=prior,drift=drift,threshold=threshold),
                correct=scores['correct'],wrong=scores['wrong'],missed=scores['missed'],
                cost=scores['wrong']*5+scores['missed']))
    pick = min(curve,key=lambda r:(r['cost'],-r['correct'],-r['options']['threshold'],
                                   abs(.25-r['options']['prior']),abs(.05-r['options']['drift'])))
    save(TARGET/'development.json',record)
    save(TARGET/'policy.json',pick['options'])
    save(TARGET/'fit.json',dict(done=now(),seconds=perf_counter()-start,grid=curve,selected=pick,
         code=sha(Path(__file__)),engine=sha(Path(cb.__file__)),source=sha(OUT/'setup.json'),
         role='Development only on the first synthetic worlds. Minimize 5 wrong vs 1 excess clarification.'))
    print(pick)
    for drift in (0.,.01,.05,.2,.5):
        print(drift,min((r for r in curve if r['options']['drift']==drift),key=lambda x:x['cost']))


if __name__=='__main__':
    fit()
