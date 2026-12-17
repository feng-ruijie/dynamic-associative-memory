"""Portable inference for development-frozen session-return estimators."""
import numpy as np


def forecast(logits,sizes):
    starts=np.cumsum(sizes)-sizes
    z=logits-np.repeat(np.maximum.reduceat(logits,starts),sizes)
    mass=np.exp(z)
    p=mass/np.repeat(np.add.reduceat(mass,starts),sizes)
    maxima=np.flatnonzero(z==0)
    return maxima[np.searchsorted(maxima,starts)]-starts,p


def predict(x,sizes,method):
    n=method['columns']
    x=x[:,:n].astype(float)
    if method['model']=='linear':
        w=method['params']
        logit=x@(np.array(w['coef'][:n])/np.array(w['scale'][:n]))
    else:
        starts=np.cumsum(sizes)-sizes
        avg=np.add.reduceat(x,starts,axis=0)/sizes[:,None]
        peak=np.maximum.reduceat(x,starts,axis=0)
        X=np.column_stack([x,x-np.repeat(peak,sizes,axis=0),x-np.repeat(avg,sizes,axis=0)])
        w=method['params']
        logit=np.full(len(X),w['bias'],dtype=float)
        for tree in w['trees']:
            stack=[(0,np.arange(len(X)))]
            while stack:
                i,idx=stack.pop()
                col,cut,left,right,v,leaf=tree[i]
                if leaf:
                    logit[idx]+=v
                else:
                    mask=X[idx,col]<=cut
                    stack.append((left,idx[mask]))
                    stack.append((right,idx[~mask]))
    return forecast(logit,sizes)
