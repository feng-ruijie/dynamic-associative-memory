"""Verify learned controls before locking a cross-project test."""
from pathlib import Path
from time import perf_counter
import numpy as np
from associative_memory import companion as cp
from .train import MODELS,matrix,load
from .predict import score
from .collect import RUN,read,sha,save,now


def relevance(rows,choices,field='eligible'):
    present = []
    for r in rows:
        keep = set(r[field])
        flag = [k in keep for k in r['order']]
        present.append(flag+[False]*(72-len(flag)))
    return np.array(present,dtype='i1')[np.arange(len(rows))[:,None,None],choices]


def run():
    begin = perf_counter()
    x,sizes = matrix('validate')
    rows = load('validate')
    packs = {k:read(RUN/(k+'.trees.json')) for k in MODELS}
    out,names = score(x,sizes,dict(fields=list(cp.FIELDS)),packs,controls=False)
    hits = relevance(rows,out['choices'])
    keep = np.array([bool(r['eligible']) for r in rows])
    measures={}
    for i,k in enumerate(names):
        top1 = hits[keep,i,0].mean()
        top3 = hits[keep,i].any(1).mean()
        measures[k]=dict(top1=float(top1),top3=float(top3))
        print(k,round(top1,4),round(top3,4),flush=True)
    with (RUN/'dev.npz').open('xb') as f:
        np.savez_compressed(f,**out)
    save(RUN/'dev.json',dict(n=len(rows),paired=int(keep.sum()),methods=names,measures=measures,
         code=sha(Path(__file__)),done=now(),seconds=perf_counter()-begin,predictions=sha(RUN/'dev.npz')))


if __name__=='__main__':
    run()
