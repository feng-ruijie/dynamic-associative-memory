"""Verify transport, score prediction-rank changes, and separate coverage vs ranking."""
from pathlib import Path
from time import perf_counter
import sys,numpy as np
from .peers import matrix,load
from .peer_freeze import models
from .peer_predict import compute,sha,read
from .extension import MORE
from .collect import now,save
from .score import paired,relevance
from scripts.return_study.paths import receipt

LOCK = 'c5ad723f1edbba9d6894d572cf47dd16b8843cef86dbb09f710893db49db0551'


def local():
    start=perf_counter()
    lock=read(MORE/'novelty.lock.json')
    assert sha(MORE/'novelty.lock.json')==LOCK
    x,sizes=matrix('fresh')
    result,names=compute(x,sizes,models(),lock['settings'])
    with (MORE/'local.npz').open('xb') as f:
        np.savez_compressed(f,**result)
    save(MORE/'local.json',dict(seconds=perf_counter()-start,done=now(),lock=LOCK,names=names,
             output=sha(MORE/'local.npz'),script=sha(Path(__file__))))
    print(names,perf_counter()-start)


def evaluate():
    t=perf_counter()
    lock=read(MORE/'novelty.lock.json')
    assert sha(MORE/'novelty.lock.json')==LOCK
    record=read(MORE/'done.json')
    check=read(MORE/'local.json')
    assert (MORE/'infer.exit').read_text().strip()=='0' and record['lock']==check['lock']==LOCK
    assert record['output']==sha(MORE/'out.npz') and check['output']==sha(MORE/'local.npz')
    names=record['names']
    assert names==check['names']
    with np.load(MORE/'local.npz') as a,np.load(MORE/'out.npz') as b:
        assert np.array_equal(a['scores'],b['scores']) and np.array_equal(a['choices'],b['choices'])
        pred=b['choices']
    assert lock['labels']==sha(MORE/'fresh.labels.gz')
    rows=load('fresh')
    y=relevance(rows,pred)
    groups=np.array([r['repo'] for r in rows])
    lengths=np.asarray([len(r['eligible']) for r in rows])
    active=lengths>0
    linked=np.array([bool(r['linked']) for r in rows])
    found=np.array([bool(set(r['order'])&set(r['eligible'])) for r in rows])
    mixtures=np.asarray([len(r['eligible'])>len(r['linked'])>0 for r in rows])
    comparisons=[('novel','complete'),('novel','structure'),('novel','direct'),('novel','sibling'),
                 ('novel','fixed_slot'),('sibling','rich'),('sibling','shuffle_peers'),
                 ('sibling','timeless'),('complete','direct'),('complete','cohort')]
    result={}
    for name,mask in [('new',active&~linked),('linked',linked),('overall',active),
                      ('mixed',mixtures),('new_reachable',active&~linked&found)]:
        g=groups[mask]
        hit=y[mask].max(axis=2)
        top=y[mask,:,0]
        recall=y[mask].sum(axis=2)/lengths[mask,None]
        by_project={p:dict(n=int((g==p).sum()),
            hits={k:int(hit[g==p,i].sum()) for i,k in enumerate(names)}) for p in sorted(set(g))}
        metrics = {}
        for i,key in enumerate(names):
            metrics[key]=dict(hits=int(hit[:,i].sum()),macro=100*float(np.mean(
                [hit[g==p,i].mean() for p in by_project])),
                top1_macro=100*float(np.mean([top[g==p,i].mean() for p in by_project])),
                recall_macro=100*float(np.mean([recall[g==p,i].mean() for p in by_project])))
        diffs = {}
        for a,b in comparisons:
            delta=hit[:,names.index(a)].astype(int)-hit[:,names.index(b)]
            diffs[a+'-'+b]=dict(paired(g,100*delta),gained=int((delta>0).sum()),lost=int((delta<0).sum()))
        result[name]=dict(n=int(mask.sum()),ceiling=int(found[mask].sum()),methods=metrics,paired_pp=diffs,
                          projects=by_project)
        print(name,int(mask.sum()),*(round(metrics[k]['macro'],2) for k in
              ('direct','complete','structure','rich','sibling','novel','fixed_slot')),
              np.round(diffs['novel-complete']['bounds'],2))
    receipt(MORE/'results.json',dict(registered=LOCK,n=len(rows),results=result,local_remote_exact=True,
           code=sha(Path(__file__)),remote=record,done=now(),seconds=perf_counter()-t))


if __name__=='__main__':
    assert __debug__
    if '--local' in sys.argv:
        local()
    else:
        evaluate()
