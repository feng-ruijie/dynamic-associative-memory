"""Select projection and change priors on the two earlier synthetic datasets only."""
from pathlib import Path
from itertools import product
from time import perf_counter
import numpy as np
from associative_memory import local_binding as lb, task_resume
from scripts.return_study.paths import ROOT, RUN as PREVIOUS, EXP, now, sha, read, save, receipt, DAY

RUN = ROOT/'runs/return-bundle-20261215'
RUN.mkdir(exist_ok=True)
DEPLOY = ROOT/'configs/local-binding.json'


def main():
    started = perf_counter()
    examples = []
    paths = []
    for old in ('operator','binding'):
        d = PREVIOUS/old
        paths.append(sha(d/'setup.json'))
        for item,label in zip(read(d/'input.json'),read(d/'labels.json'),strict=True):
            assert item['key']==label['key']
            q = item['request']
            events = sorted(item['events'],key=lambda e:e['time'])
            tasks,_,h = task_resume._replay(events,q['project'])
            examples.append((old,item['key'],tasks,h,q['active_view'],q['context'],label['truth'].get('task')))
    matrix = []
    traces = {}
    for prior in (.10,.25,.5,1.):
        cache = [lb.hypotheses(t,h,v,c,prior=prior) for _,_,t,h,v,c,_ in examples]
        for drift,local in product((.01,.05,.2,.5),(0.,.5,1.)):
            results = [lb.resolve(s,drift=drift,local=local,threshold=.5) for s in cache]
            traces[str((prior,drift,local))] = [[case[1],p.masses] for case,p in zip(examples,results)]
            for threshold in (.5,.55,.60,.65,.7,.75,.8):
                wrong = missed = 0
                for case,p in zip(examples,results):
                    guess = p.task if max(p.masses.values(),default=0.)>=threshold else None
                    if guess!=case[-1]:
                        if guess is None:
                            missed += 1
                        else:
                            wrong += 1
                matrix.append(dict(settings=dict(prior=prior,drift=drift,local=local,threshold=threshold),
                                   hits=len(examples)-wrong-missed,wrong=wrong,missed=missed,cost=5*wrong+missed))
    def order(r):
        return r['cost'],-r['hits'],-r['settings']['threshold'],r['settings']['local']
    best = min(matrix,key=order)
    direct = min((r for r in matrix if r['settings']['local']==0.),key=order)
    for item in [best,direct]:
        print(item)
    save(RUN/'dev.outputs.json',traces)
    save(DEPLOY,best['settings'])
    save(RUN/'fit.json',dict(done=now(),seconds=perf_counter()-started,prior_synthetic=paths,n=len(examples),
         curve=matrix,chosen=best,global_only=direct,script=sha(Path(__file__)),model=sha(DEPLOY),
         implementation=sha(Path(lb.__file__)),criterion='Minimize 5 wrong + 1 unnecessary clarification. '
         'Earlier operator and binding episodes are now development only.'))


if __name__=='__main__':
    main()
