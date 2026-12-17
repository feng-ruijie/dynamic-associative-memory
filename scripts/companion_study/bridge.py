"""Retrospective shuffle of query-to-neighbor ranks, without changing the co-edit graph."""
from collections import defaultdict
from pathlib import Path
from random import Random
from time import perf_counter
from itertools import groupby
from math import sqrt,log1p
import json
import numpy as np

from .cold import OUT,path,load,arrays,sha,read,now,tr
from .cold_score import verify
from .collect import ROOT
from .predict import raw,rank
from .dev import relevance
from .score import paired
from scripts.return_study.paths import receipt

DEST = ROOT/'runs/companion-bridge-20261215'
DEST.mkdir(exist_ok=True)
REPEATS = 6


def generate(graph,seed,roster,rng):
    pr,cg=tr.pr,tr.cg
    parent,_,ext,words,grams,*_ = pr.tokens(seed)
    def score(k):
        r=cg.lexical(seed,k)
        p=pr.tokens(k)
        return r[13]+.15*r[3]+.25*pr.sim(words,p[3])+.40*pr.sim(grams,p[4])
    via=sorted(graph.index,key=lambda k:(-score(k),-len(graph.index[k]),k))[:24]
    weights=[max(.025,score(k)) for k in via]
    relations=defaultdict(list)
    slots=set(roster)
    for i,anchor in enumerate(via):
        source=graph.index[anchor]
        for partner,h in graph._linked(anchor).items():
            if partner in slots:
                relations[partner].append((i,len(h)/len(source),pr.tokens(anchor)[2]==ext))
    orders=[list(range(len(via)))]
    for _ in range(REPEATS):
        orders.append(rng.sample(orders[0],len(via)))
    # Seven quantities depend on the similarity rank; all other columns stay unchanged.
    result = np.zeros((len(orders),len(roster),7),dtype='f4')
    for j,key in enumerate(roster):
        entries=relations[key]
        if not entries:
            continue
        strength=score(key)
        for q,order in enumerate(orders):
            items=sorted((order[i],v,same) for i,v,same in entries)
            flow=[weights[i]*fraction/sqrt(1.+i) for i,fraction,_ in items]
            total=sum(flow)
            result[q,j]=[total,sum(v for v,(_,_,same) in zip(flow,items) if same),max(flow),
                         float(items[0][0]==0),sum(i<5 for i,_,_ in items),
                         1./(items[0][0]+1),total*strength]
    return result


def build():
    t=perf_counter()
    seed=7812337
    rng=Random(seed)
    original,_,_=verify()
    data,n=arrays('unseen')
    rows=load('unseen')
    cols=[tr.LABELS.index(k) for k in ('mass','same_kind','max','top_peer','top5','first_match','direct_affinity')]
    assert not (set(cols)&set(range(tr.FOLDER_N)))
    offset=0
    out=np.zeros((1+REPEATS,len(data),len(cols)),dtype='f4')
    for repo,group in groupby(rows,key=lambda r:r['repo']):
        planned={row['step']:row for row in group}
        g=tr.cg.CompanionGraph()
        with path(repo).open(encoding='utf8') as f:
            for step,line in enumerate(f):
                commit,ts,changes=json.loads(line)
                if step in planned:
                    item=planned[step]
                    assert item['commit']==commit
                    values=generate(g,item['seed'],item['order'],rng)
                    out[:,offset:offset+item['n']]=values
                    offset+=item['n']
                g.observe(sorted({p for op,p in changes if op!='D'}),day=ts//86400,
                          deleted=sorted({p for op,p in changes if op=='D'}))
        print(repo,offset,round(perf_counter()-t,2),flush=True)
    assert offset==len(data)
    assert np.array_equal(out[0],data[:,cols])
    with (DEST/'perturb.npz').open('xb') as f:
        np.savez_compressed(f,values=out)
    receipt(DEST/'lock.json',dict(done=now(),seconds=perf_counter()-t,columns=cols,seed=seed,
            repeats=REPEATS,script=sha(Path(__file__)),inputs=sha(OUT/'cold.lock.json'),
            output=sha(DEST/'perturb.npz'),condition='Shuffle only the rank and weight assigned to the same '
            'top 24 neighboring paths. Keep the roster, original graph, link occurrences, folder features '
            'and direct path evidence fixed. Mean over six randomizations per request. Post-hoc diagnostic.'))


def evaluate():
    start=perf_counter()
    cfg=read(DEST/'lock.json')
    assert cfg['output']==sha(DEST/'perturb.npz') and cfg['script']==sha(Path(__file__))
    all_top,_,names=verify()
    main=all_top[:,names.index('transfer')]
    x,sizes=arrays('unseen')
    rows=load('unseen')
    pack=read(OUT/'heads.json')['transfer']
    with np.load(DEST/'perturb.npz') as z:
        values=z['values']
    selections=[]
    for v in values:
        x[:,cfg['columns']]=v
        selections.append(rank(raw(x,sizes,pack),sizes))
    pred=np.stack(selections,axis=1)
    assert np.array_equal(pred[:,0,:],main)
    out=DEST/'selections.npy'
    if out.exists():
        assert np.array_equal(np.load(out),pred)
    else:
        np.save(out,pred,allow_pickle=False)
    hits=relevance(rows,pred)
    mask=np.array([bool(r['eligible']) for r in rows])
    grouping=np.array([r['repo'] for r in rows])[mask]
    results={}
    for k in [1,3]:
        mat=hits[mask,:,:k].max(axis=2)
        avg=mat[:,1:].mean(axis=1)
        diff=100*(mat[:,0]-avg)
        results[str(k)]=dict(n=len(mat),original=int(mat[:,0].sum()),replicates=mat[:,1:].sum(0).tolist(),
                             delta_pp=paired(grouping,diff))
    receipt(DEST/'report.json',dict(done=now(),seconds=perf_counter()-start,results=results,
            lock=sha(DEST/'lock.json'),output=sha(out),api_cny=0,input_tokens=0,output_tokens=0))
    print(results)


if __name__=='__main__':
    assert __debug__
    if not (DEST/'lock.json').exists():
        build()
    evaluate()
