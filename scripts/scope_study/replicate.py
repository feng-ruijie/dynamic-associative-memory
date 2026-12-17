"""Fix an operating point on old simulations. Replicate on unseen users, same generator."""
from pathlib import Path
from time import perf_counter
import gzip,json
import numpy as np

from . import noise
from .io import RUN,now,read,sha,save

OUT=RUN/'replicate'
SEED=40938071
N=6000
GRID=(.53,.54,.55,.56,.565,.57,.575)


def choose():
    with gzip.open(noise.OUT/'results.gz','rt') as f:
        y=read(noise.OUT/'labels.json')
        data=[]
        for line,row in zip(f,y,strict=True):
            forecast=json.loads(line)
            assert forecast['id']==row['id']
            for r,actual in zip(forecast['answers'],row['actual'],strict=True):
                p=r['distribution']
                k=max(p,key=p.get)
                data.append((p[k] if r['confirmed'] else 0.,int(k==actual)))
    x=np.asarray(data)
    frontier=[]
    for threshold in GRID:
        selected=x[:,0]>threshold
        wrong=int((selected&(x[:,1]==0)).sum())
        ask=len(x)-int(selected.sum())
        frontier.append(dict(threshold=threshold,wrong=wrong,ask=ask))
    controls=read(noise.OUT/'summary.json')['results']['all']['methods']
    prior=controls['ask_once']
    allowable=[p for p in frontier if p['ask']<=prior['ask']-len(x)*.01]
    winner=min(allowable,key=lambda z:z['wrong'])
    return frontier,winner,prior


def main():
    start=perf_counter()
    curve,pick,reference=choose()
    print(pick)
    OUT.mkdir(exist_ok=True)
    assert noise.SEED+noise.N<SEED
    save(OUT/'policy.json',dict(registered=now(),seconds=perf_counter()-start,train=sha(noise.OUT/'summary.json'),
        dev=curve,prior=reference,chosen=pick,script=sha(Path(__file__)),seed=SEED,subjects=N,
        question='After at least one independently observed post-expiry action, commit to the most likely '
        'candidate if posterior exceeds the chosen cutoff. Choose the fewest calibration errors subject to one percentage '
        'point more coverage than ask_once on the 3000 prior users; not cost-optimal at 5:1. '
        'Primary comparison to ask_once: both wrong decisions and clarifications should fall. '
        'Paired bootstrap by new profile, 10000 draws seed 20261215. Also show all, post-trial count, '
        'and 0.8 decision-cost threshold. New users from the SAME simulated law; no claim of field efficacy.'))
    noise.OUT,noise.SEED,noise.N=OUT,SEED,N
    noise.build()
    print(sha(OUT/'policy.json'))


if __name__=='__main__':
    assert __debug__
    main()
