"""Group validation of shared linear scorers. This program reads only development targets."""
import argparse
import hashlib
import json
from datetime import datetime
from time import perf_counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from associative_memory import workflow_rank as wr
from .freeze import ROOT,RUN,save,sha


def train(cases,answer):
    return [answer[c['id']]['actual'] for c in cases]


def build_features(cases,sim,*,shuffle=None):
    return [wr.WorkflowMemory(c['history'],c['tools']).evidence(c['query'],sim[c['id']],shuffle=shuffle)
            for c in cases]


def fit(tables,targets,fields,alpha):
    cols=[wr.FEATURES.index(f) for f in fields]
    dim=len(cols)
    # Listwise log likelihood, one unit per case regardless of roster length.
    n=len(tables)
    max_n=max(map(len,tables))
    X=np.zeros((n,max_n,dim))
    mask=np.zeros((n,max_n),bool)
    for i,(table,target) in enumerate(zip(tables,targets,strict=True)):
        a=wr.features(table)[:,cols]
        X[i,:len(table)]=a-a[list(table).index(target)]
        mask[i,:len(table)]=True

    def cost(w):
        logits=X@w
        logits[~mask]=-np.inf
        high=logits.max(axis=1,keepdims=True)
        ex=np.exp(logits-high)
        z=ex.sum(axis=1,keepdims=True)
        loss=float((np.log(z)+high).mean()+alpha*.5*(w@w))
        grad=np.einsum('ij,ijk->k',ex/z,X)/n+alpha*w
        return loss,grad
    opt=minimize(cost,np.zeros(dim),jac=True,method='L-BFGS-B',options={'maxiter':200,'gtol':1e-8})
    assert opt.success and np.isfinite(opt.x).all()
    return dict(zip(fields,opt.x.tolist(),strict=True))


def accuracy(tables,labels,weights):
    return sum(wr.rank(t,weights)[0][0]==a for t,a in zip(tables,labels,strict=True))


def crossval(cases,truth,sim):
    labels=train(cases,truth)
    n=len(cases)
    folds=[int(hashlib.sha256(truth[x['id']]['session'].encode()).hexdigest(),16)%5 for x in cases]
    features=build_features(cases,sim)
    options={'content':wr.CONTENT,'frequency':wr.CONTENT+wr.FREQUENCY,'dynamic':wr.FEATURES}
    out={}
    params={}
    for mode,fields in options.items():
        best=None
        for alpha in (.003,.01,.03,.10,.30,1.0):
            keys=[None]*n
            for f in range(5):
                tr=[i for i in range(n) if folds[i]!=f]
                w=fit([features[i] for i in tr],[labels[i] for i in tr],fields,alpha)
                for i in range(n):
                    if folds[i]==f:
                        keys[i]=wr.rank(features[i],w)[0][0]
            score=sum(t==p for t,p in zip(labels,keys,strict=True))
            out[f'{mode}/{alpha}']=dict(score=score,guess=keys)
            best=max(best or (0,0),(score,alpha))
        params[mode]=dict(score=best[0],alpha=best[1],weights=fit(features,labels,fields,best[1]))
    simple={k:accuracy(features,labels,{k:1.}) for k in ('request','tool','interaction','episode','times')}
    return params,out,simple


def main():
    start=perf_counter()
    data=json.loads((RUN/'data.json').read_bytes())
    assert sha(RUN/'dev.inputs.json')==data['versions']['dev']['inputs']
    assert sha(RUN/'dev.targets.json')==data['versions']['dev']['targets']
    assert sha(RUN/'dev.sim.json')==json.loads((RUN/'dev.build.json').read_bytes())['output']
    cases=json.loads((RUN/'dev.inputs.json').read_bytes())
    answers={r['id']:r for r in json.loads((RUN/'dev.targets.json').read_bytes())}
    sim=json.loads((RUN/'dev.sim.json').read_bytes())
    assert set(answers)==set(sim)=={x['id'] for x in cases}
    params,oof,simple=crossval(cases,answers,sim)
    print('single cues',simple)
    for k,v in params.items():
        print(k,v['score'],v['alpha'],{m:round(w,3) for m,w in v['weights'].items()})
    summary=dict(time=datetime.now().astimezone().isoformat(),seconds=perf_counter()-start,n=len(cases),simple=simple,
                 config=params,oof=oof,source=sha(Path(__file__)),core=sha(Path(wr.__file__)))
    save(RUN/'dev-ranking-v1.json',summary)


if __name__=='__main__':
    main()
