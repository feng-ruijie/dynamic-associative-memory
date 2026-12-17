"""Allow the model to gate active memories by timing and confidence.

Fit on development histories only. Export numeric splits without pickle.
"""
import numpy as np
from pathlib import Path
from time import perf_counter
from sklearn.ensemble import HistGradientBoostingClassifier
import sklearn
from threadpoolctl import threadpool_limits

from .corpus import RUN,read,sha,save,now
from associative_memory import session_recall as sr


def export(model):
    trees=[]
    for iteration in model._predictors:
        nodes,=iteration
        trees.append([[int(t['feature_idx']),float(t['num_threshold']),int(t['left']),
                       int(t['right']),float(t['value']),bool(t['is_leaf'])] for t in nodes.nodes])
    return dict(bias=float(model._baseline_prediction.ravel()[0]),trees=trees)


def augment(x,sizes):
    starts=np.cumsum(sizes)-sizes
    peak=np.maximum.reduceat(x,starts,axis=0)
    av=np.add.reduceat(x,starts,axis=0)/sizes[:,None]
    return np.column_stack([x,x-np.repeat(peak,sizes,axis=0),x-np.repeat(av,sizes,axis=0)])


def margins(model,x):
    y=np.full(len(x),model['bias'],dtype=float)
    for tree in model['trees']:
        stack=[(0,np.arange(len(x)))]
        while stack:
            i,idx=stack.pop()
            column,cut,l,r,w,leaf=tree[i]
            if leaf:
                y[idx]+=w
            else:
                branch=x[idx,column]<=cut
                stack.append((l,idx[branch]))
                stack.append((r,idx[~branch]))
    return y


def solve():
    from .fit import evaluate
    from .nonlinear import forecast
    start=perf_counter()
    records=read(RUN/'dev.evaluation.json')
    info=read(RUN/'dev.features.json')
    assert sha(RUN/'dev.design.npz')==info['features']
    z=np.load(RUN/'dev.design.npz',allow_pickle=False)
    sizes=z['sizes'].astype(int)
    starts=np.cumsum(sizes)-sizes
    labels=np.array([r['answer'] for r in records])
    y=np.zeros(sum(sizes),int)
    y[starts+labels]=1
    terminal=np.array([r['terminal'] for r in records])
    folds=np.array([int(r['repo'],16)//4%5 for r in records])
    foldrows=np.repeat(folds,sizes)
    results={}
    for name,n in [('content',len(sr.CONTENT)),('frequency',len(sr.CONTENT+sr.FREQUENCY)),
                   ('dynamic',len(sr.ALL))]:
        x=augment(z['X'][:,:n].astype(float),sizes)
        curve=[]
        for depth in [2,4]:
            options=dict(max_depth=depth,learning_rate=.08,l2_regularization=3.,min_samples_leaf=30,
                         max_iter=80,early_stopping=False,random_state=414)
            scores=np.zeros(len(y))
            for f in range(5):
                keep=foldrows!=f
                m=HistGradientBoostingClassifier(**options).fit(x[keep],y[keep])
                scores[~keep]=m.decision_function(x[~keep])
            guess,p=forecast(scores,sizes)
            nll=-np.log(np.maximum(p[starts+labels],1e-12))
            entry=dict(depth=depth,hits=int((labels==guess).sum()),
                    terminal_hits=int((labels[terminal]==guess[terminal]).sum()),
                    switch_hits=int(np.sum((labels!=0)&(labels==guess))),
                    terminal_nll=float(nll[terminal].mean()),nll=float(nll.mean()))
            print(name,entry,flush=True)
            m=HistGradientBoostingClassifier(**options).fit(x,y)
            packed=export(m)
            assert np.allclose(margins(packed,x),m.decision_function(x),atol=1e-10)
            curve.append(dict(**entry,params=packed,predictions=guess.tolist()))
        results[name]=curve
    dest=RUN/'boost.json'
    obj=dict(finished=now(),seconds=perf_counter()-start,sklearn=sklearn.__version__,results=results,
             engine=sha(Path(sr.__file__)),code=sha(Path(__file__)))
    if dest.exists():
        for k in ('seconds','finished'):
            obj[k]=read(dest)[k]
    save(dest,obj)


if __name__=='__main__':
    with threadpool_limits(1):
        solve()
