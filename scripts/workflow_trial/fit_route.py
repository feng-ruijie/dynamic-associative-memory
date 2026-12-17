"""Fit and check workflow routing on development sessions only."""
import json
from datetime import datetime
import numpy as np
from scipy.optimize import minimize
from pathlib import Path
from time import perf_counter

from associative_memory import workflow_route as route
from associative_memory import workflow_rank as wr
from .freeze import RUN,sha,save
from .encode import read


def optimize(vectors,targets,alpha):
    n=len(vectors)
    dims=(n,max(map(len,vectors)),vectors[0].shape[1])
    X=np.zeros(dims)
    mask=np.zeros(dims[:2],bool)
    for i,(a,y) in enumerate(zip(vectors,targets,strict=True)):
        X[i,:len(a)]=a-a[y]
        mask[i,:len(a)]=True
    def objective(w):
        scores=X@w
        scores[~mask]=-np.inf
        maxima=scores.max(axis=1,keepdims=True)
        e=np.exp(scores-maxima)
        mass=e.sum(axis=1,keepdims=True)
        loss=float((np.log(mass)+maxima).mean()+.5*alpha*(w@w))
        gradient=np.einsum('ij,ijk->k',e/mass,X)/n+alpha*w
        return loss,gradient
    opt=minimize(objective,np.zeros(dims[-1]),jac=True,method='L-BFGS-B',options={'maxiter':200})
    assert opt.success
    return opt.x


def tune(fields,source,truth,folds):
    vectors=[route.normalize(x,fields) for x in source]
    options={}
    for alpha in (.003,.01,.03,.1,.3,1.):
        labels=[]
        probabilities=[]
        for f in range(5):
            fit=[i for i,r in enumerate(folds) if r!=f and len(source[i])>1]
            w=optimize([vectors[i] for i in fit],[truth[i] for i in fit],alpha)
            for i in range(len(source)):
                if folds[i]==f:
                    v=vectors[i]@w
                    p=np.exp(v-v.max())
                    p/=p.sum()
                    probabilities.append(float(p[truth[i]]))
                    labels.append(int(int(np.argmax(p))==truth[i]))
        options[alpha]=dict(hits=sum(labels),nll=float(-np.mean(np.log(probabilities))))
    alpha=min(options,key=lambda a:options[a]['nll'])
    fit=[i for i,g in enumerate(source) if len(g)>1]
    params=optimize([vectors[i] for i in fit],[truth[i] for i in fit],alpha)
    return dict(alpha=alpha,grid={str(k):v for k,v in options.items()},weights=dict(zip(fields,params.tolist())))


def main():
    start=perf_counter()
    raw=read(RUN/'dev.inputs.json')
    y={x['id']:x for x in read(RUN/'dev.targets.json')}
    sim=read(RUN/'dev.sim.json')
    import hashlib
    folds=[int(hashlib.sha256(y[x['id']]['session'].encode()).hexdigest(),16)%5 for x in raw]
    groups=[route.episodes(wr.WorkflowMemory(x['history'],x['tools']),x['query'],sim[x['id']]) for x in raw]
    intended=[y[x['id']]['focus_index'] for x in raw]
    contexts=[[s.context for s in g] for g in groups]
    tools=[list(g[i].actions.values()) for g,i in zip(groups,intended)]
    action=[list(g[i].actions).index(y[x['id']]['actual']) for x,g,i in zip(raw,groups,intended)]
    parameters={'episode':tune(route.GROUP,contexts,intended,folds),
                'content':tune(route.DESCRIPTORS,tools,action,folds),
                'linked':tune(route.DESCRIPTORS+route.LINKS,tools,action,folds)}
    dev={}
    for mode in ('content','linked'):
        flds=route.DESCRIPTORS if mode=='content' else route.DESCRIPTORS+route.LINKS
        guesses={}
        for f in range(5):
            def estimate(src,labels,fields,alpha):
                idx=[j for j in range(len(src)) if folds[j]!=f and len(src[j])>1]
                return dict(zip(fields,optimize([route.normalize(src[i],fields) for i in idx],
                                      [labels[i] for i in idx],alpha)))
            p=estimate(contexts,intended,route.GROUP,parameters['episode']['alpha'])
            q=estimate(tools,action,flds,parameters[mode]['alpha'])
            for i,x in enumerate(raw):
                if folds[i]==f:
                    guesses[x['id']]=route.route(groups[i],p,q)[0][0]
        dev[mode]=dict(guesses=guesses,correct=sum(v==y[k]['actual'] for k,v in guesses.items()))
        print(mode,dev[mode]['correct'])
    for k,v in parameters.items(): print(k,v['alpha'],v['grid'][str(v['alpha'])],{key:round(w,3) for key,w in v['weights'].items()})
    record=dict(time=datetime.now().astimezone().isoformat(),seconds=perf_counter()-start,
                development=dev,parameters=parameters,script=sha(Path(__file__)),engine=sha(Path(route.__file__)))
    save(RUN/'dev-ranking-v2.json',record)


if __name__=='__main__':
    main()
