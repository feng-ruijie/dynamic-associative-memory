"""Re-use the frozen first-parent replay protocol on the new project list."""
from __future__ import annotations

import gzip,json,sys
from collections import Counter
from pathlib import Path
from time import perf_counter
import numpy as np
from .common import now,read,sha,save,encode,ROOT
from .public_data import OUT,SOURCE,REPOS,collect,prepare,cold,peer_recall,companion


def records(repo,mode):
    if mode=='new':
        original=cold.path
        try:
            cold.path=lambda r:SOURCE/(collect.slug(r)+'.jsonl')
            yield from cold.records(repo)
        finally:
            cold.path=original
        return
    previous=prepare.SOURCE
    try:
        prepare.SOURCE=SOURCE
        ledger=peer_recall.PeerIndex()
        file=SOURCE/(collect.slug(repo)+'.jsonl')
        with file.open(encoding='utf8') as f:
            steps=iter(f)
            for item,x in prepare.examples(repo):
                while ledger.tick<item['step']:
                    _,stamp,changes=json.loads(next(steps))
                    ledger.observe(sorted({p for op,p in changes if op!='D'}),stamp//86400,
                                   sorted({p for op,p in changes if op=='D'}))
                assert ledger.tick==item['step']
                extra=ledger.extra(item['seed'],item['order'])
                yield item,np.column_stack([x,extra])
    finally:
        prepare.SOURCE=previous


def build(mode):
    start=perf_counter()
    assert mode in ('seen','new')
    spec=read(OUT/'registered.json')
    assert all(sha(ROOT/f)==digest for f,digest in spec['inputs'].items())
    assert spec['repositories']==list(REPOS)
    assert all((SOURCE/(collect.slug(repo)+'.json')).exists() for repo in REPOS)
    counts=Counter()
    lengths=[]
    features=[]
    path=OUT/(mode+'.cases.gz')
    with gzip.open(path,'xt',encoding='utf8',compresslevel=4) as out:
        for project in REPOS:
            for item,x in records(project,mode):
                assert item['repo']==project and item['n']==len(x)
                assert not set(item['order'])&{item['seed']}
                out.write(encode(item)+'\n')
                features.append(x)
                lengths.append(len(x))
                counts[project]+=1
            print(mode,project,counts[project],round(perf_counter()-start,2),flush=True)
    matrix=OUT/(mode+'.npz')
    x=np.vstack(features)
    with matrix.open('xb') as f:
        np.savez_compressed(f,X=x,sizes=np.asarray(lengths,dtype='u1'))
    save(OUT/(mode+'.design.json'),dict(done=now(),seconds=perf_counter()-start,projects=counts,
        script=sha(Path(__file__)),cases=len(lengths),shape=x.shape,source=sha(OUT/'registered.json'),
        labels=sha(path),design=sha(matrix)))
    print(mode,len(lengths),matrix.stat().st_size,flush=True)


def load_cases(mode):
    path=OUT/(mode+'.cases.gz')
    assert sha(path)==read(OUT/(mode+'.design.json'))['labels']
    with gzip.open(path,'rt',encoding='utf8') as f:
        yield from map(json.loads,f)


if __name__=='__main__':
    assert __debug__
    build(sys.argv[1])
