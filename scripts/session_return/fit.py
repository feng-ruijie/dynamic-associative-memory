"""Training-only parameter estimation. Never load holdout outcomes here."""
import numpy as np
from scipy.optimize import minimize
from collections import Counter
from pathlib import Path
import json,sys
from time import perf_counter

from associative_memory import session_recall as sr
from .corpus import RUN,read,sha,save,now


def fit(X,sizes,target,dimension,weights,penalty):
    starts=np.cumsum(sizes)-sizes
    y=target+starts
    values=X[:,:dimension].astype(float)
    scale=np.maximum(np.std(values,axis=0),.025)
    design=(values-np.repeat(values[y],sizes,axis=0))/scale
    prior=weights/weights.sum()
    w=np.repeat(prior,sizes)
    def cost(theta):
        logits=design@theta
        maxima=np.maximum.reduceat(logits,starts)
        t=np.exp(logits-np.repeat(maxima,sizes))
        den=np.add.reduceat(t,starts)
        total=prior@(np.log(den)+maxima)+.5*penalty*(theta@theta)
        gradient=(t*w/np.repeat(den,sizes))@design+penalty*theta
        return total,gradient
    sol=minimize(cost,np.zeros(dimension),jac=True,method='L-BFGS-B',options={'maxiter':180})
    assert sol.success
    return dict(coef=sol.x.tolist()+[0.]*(X.shape[1]-dimension),scale=scale.tolist()+[1.]*(X.shape[1]-dimension))


def evaluate(X,sizes,params):
    starts=np.cumsum(sizes)-sizes
    z=X.astype(float)@(np.array(params['coef'])/params['scale'])
    logits=z-np.repeat(np.maximum.reduceat(z,starts),sizes)
    p=np.exp(logits)
    p/=np.repeat(np.add.reduceat(p,starts),sizes)
    guesses=np.flatnonzero(logits==0)
    winner=guesses[np.searchsorted(guesses,starts)]
    return winner-starts,p


def main():
    start=perf_counter()
    meta=read(RUN/'dev.features.json')
    assert meta['features']==sha(RUN/'dev.design.npz')
    groups=read(RUN/'dev.evaluation.json')
    with np.load(RUN/'dev.design.npz',allow_pickle=False) as arr:
        X=arr['X'];sizes=arr['sizes'].astype(int)
    assert all(r['choices']==int(n) for r,n in zip(groups,sizes,strict=True))
    folds=np.array([int(r['repo'],16)//4%5 for r in groups])
    counts=Counter((r['repo'],r['user']) for r in groups)
    # Equalize workspace influence; keep the entire observed chronology.
    weights=np.array([1/counts[r['repo'],r['user']] for r in groups])
    select=np.array([r['terminal'] for r in groups])
    labels=np.array([r['answer'] for r in groups])
    steps=np.repeat(folds,sizes)
    settings={'content':len(sr.CONTENT),'frequency':len(sr.CONTENT+sr.FREQUENCY),'dynamic':len(sr.ALL)}
    results={}
    for mode,dim in settings.items():
        grid={}
        for penalty in (.001,.01,.1):
            oof=np.zeros(len(groups),int);prob=np.zeros(len(groups))
            for f in range(5):
                mask=folds!=f
                model=fit(X[steps!=f],sizes[mask],labels[mask],dim,weights[mask],penalty)
                n=sizes[~mask]
                pred,p=evaluate(X[steps==f],n,model)
                oof[~mask]=pred
                prob[~mask]=p[np.cumsum(n)-n+labels[~mask]]
            grid[str(penalty)]=dict(terminal_hits=int(np.sum((oof==labels)&select)),
               all_hits=int(np.sum(oof==labels)),nll=float(-np.average(np.log(np.maximum(prob,1e-15)),weights=weights)),
               predictions=oof.tolist())
        chosen=min(grid,key=lambda k:grid[k]['nll'])
        best=fit(X,sizes,labels,dim,weights,float(chosen))
        results[mode]=dict(chosen=chosen,params=best,grid=grid)
        print(mode,chosen,{k:(v['terminal_hits'],v['all_hits'],round(v['nll'],4)) for k,v in grid.items()})
    print('latest',int(np.sum((labels==0)&select)),int(np.sum(labels==0)))
    output=RUN/'fit.json'
    info=dict(done=now(),program=sha(Path(__file__)),model=sha(Path(sr.__file__)),
              seconds=perf_counter()-start,n=len(labels),terminal=int(np.sum(select)),results=results)
    if output.exists():
        old=read(output)
        for k in ('seconds','done'):
            info[k]=old[k]
    save(output,info)


if __name__=='__main__':
    main()
