"""Prospective, fully synthetic task-choice check, separate from factual QA."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean,stdev
from time import perf_counter
import json,sys
from associative_memory.preference import PreferenceFilter
from .task_resume_dev import ROOT,read,save,digest

D=ROOT/'runs/task-choice-20261214'
F=ROOT/'benchmarks/reproduction/experiments/task-choice-20261214.json'
SPEC=dict(status='Synthetic only. Predict task identity; no language parsing or tool calls.',
    generator='Two reusable workflows and two views per person. Each prior cycle has one success '
        'of each task in random order. A hidden correspondence between view and task flips with '
        'the stated probability per cycle. The history follows the current correspondence with '
        'person-specific probability uniform from .65 to .95. The next request samples a fresh '
        'intent from the same process. No algorithm receives the latent state or probability.',
    seed=914203,people_per_setting=1024,flip_rates=[0.,.03,.10,.25],cycles=12,
    methods=['latest','last_in_view','majority_in_view','weighted_in_view','shuffled','adaptive'],
    primary='All users pooled equally, forced choice, random tie-break fixed per user; unit is one independent '
         'simulated person. Compare adaptive posterior with last_in_view, majority and shuffled. '
         'Report all settings regardless of outcome, never infer real-user performance.',
    risk='Separate sensitivity only. Ask if predicted error times wrong-cost is no cheaper than 1 clarification.',
    program=digest(Path(__file__)),filter=digest(ROOT/'associative_memory/preference.py'))


def generate():
    D.mkdir(exist_ok=True,parents=True)
    save(D/'lock.json',SPEC)
    seed=Random(SPEC['seed'])
    cases=[]
    targets=[]
    for p in SPEC['flip_rates']:
        for _ in range(SPEC['people_per_setting']):
            preferred=seed.randrange(2)
            fidelity=seed.uniform(.65,.95)
            history=[]
            for i in range(SPEC['cycles']):
                preferred^=int(seed.random()<p)
                event=preferred^int(seed.random()>=fidelity)
                first=seed.randrange(2)
                history.extend([[first^event,first],[1-first^event,1-first]])
            view=seed.randrange(2)
            preferred^=int(seed.random()<p)
            actual=view^preferred^int(seed.random()>=fidelity)
            key=sha256(str(seed.getrandbits(128)).encode()).hexdigest()[:16]
            cases.append(dict(case=key,history=history,view=view,request='再帮我跑一轮。'))
            targets.append(dict(case=key,task=actual,rate=p))
    seed.shuffle(cases)
    save(D/'observed.json',cases)
    save(D/'intent.json',targets)


def answers():
    output=[]
    for sample in read(D/'observed.json'):
        rng=Random(sample['case'])
        v=sample['view']
        history=sample['history']
        observations=[t for view,t in history if view==v]
        tie=rng.randrange(2)
        views=[view for view,t in history]
        rng.shuffle(views)
        perm=[item[1] for view,item in zip(views,history) if view==v]
        def resolve(score):
            return tie if abs(score)<1.e-9 else int(score>0)
        def forecast(values):
            model=PreferenceFilter([0,1])
            for x in values:
                model.observe(x)
            return model.predict()
        result=forecast(observations)
        choices=dict(latest=history[-1][1],last_in_view=observations[-1],
                     majority_in_view=resolve(sum(2*x-1 for x in observations)),
                     weighted_in_view=resolve(sum((2*x-1)*.98**i for i,x in enumerate(reversed(observations)))),
                     shuffled=resolve(forecast(perm).probabilities[1]-.5),adaptive=resolve(result.probabilities[1]-.5))
        output.append(dict(case=sample['case'],actions=choices,probability_task1=result.probabilities[1],
            cost_sensitive={str(c):result.choose(wrong_cost=c,clarify_cost=1) for c in [2,3,5,10]}))
    save(D/'predictions.json',output)


def evaluate(rows):
    n=len(rows)
    wins={}
    rates={}
    for method in SPEC['methods']:
        successes=[int(row['actions'][method]==row['task']) for row in rows]
        rates[method]=dict(n=n,correct=sum(successes),rate_pct=100*mean(successes))
        ds=[int(row['actions']['adaptive']==row['task'])-c for c,row in zip(successes,rows)]
        mu=mean(ds)
        half=1.96*stdev(ds)/sqrt(n)
        wins[method]=dict(wins=ds.count(1),losses=ds.count(-1),points=100*mu,
                          approx95_points=[100*(mu-half),100*(mu+half)])
    costs={}
    for cost in (2,3,5,10):
        counts=Counter('ask' if r['cost_sensitive'][str(cost)] is None else
                       'right' if r['cost_sensitive'][str(cost)]==r['task'] else 'wrong' for r in rows)
        costs[str(cost)]=dict(ask=counts['ask'],right=counts['right'],wrong=counts['wrong'],
                              mean_cost=(counts['wrong']*cost+counts['ask'])/n)
    return dict(rates=rates,differences_vs= wins,clarification=costs)


def score():
    preds=read(D/'predictions.json')
    refs={r['case']:r for r in read(D/'intent.json')}
    assert len(refs)==len(preds)==len(set(r['case'] for r in preds))==4096
    rows=[dict(**r,rate=refs[r['case']]['rate'],task=refs[r['case']]['task']) for r in preds]
    return dict(overall=evaluate(rows),by_rate={str(f):evaluate([r for r in rows if r['rate']==f])
                                                for f in SPEC['flip_rates']})


def run():
    start=perf_counter()
    assert read(D/'lock.json')==SPEC
    answers()
    result=score()
    rep=dict(time=datetime.now().astimezone().isoformat(),seconds=perf_counter()-start,protocol=SPEC,
             status='complete synthetic stress test; no real user inference',results=result,model_calls=0,
             input_tokens=0,output_tokens=0,api_cny=0,build_calls=0,
             artifacts={p.relative_to(ROOT).as_posix():digest(p) for p in D.glob('*.json')})
    if F.exists():
        for field in ('time','seconds'):
            rep[field]=read(F)[field]
    save(F,rep)
    for r in [result['overall'],*result['by_rate'].values()]:
        print([round(v['rate_pct'],2) for v in r['rates'].values()])
    print(result['overall']['differences_vs'],digest(F))


if __name__=='__main__':
    {'generate':generate,'score':run}[sys.argv[1]]()
