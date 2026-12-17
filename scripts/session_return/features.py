"""Offline evaluation: predict from the prefix, then append the observed decision."""
from pathlib import Path
from itertools import groupby
import json,sys
from time import perf_counter
import numpy as np

from associative_memory import session_recall as sr
from .corpus import RUN,DAY,read,sha,now,save


def collect(mode):
    start=perf_counter()
    split=read(RUN/'split.json')['groups'][mode]
    src=RUN/f'{mode}.history.jsonl'
    assert sha(src)==split['sha256']
    rng=np.random.default_rng(4089)
    matrix=[]
    permuted=[]
    records=[]
    for line in src.open(encoding='utf8'):
        item=json.loads(line)
        model=sr.SessionRecall()
        current=[]
        for tick,g in groupby(sorted(item['history'],key=lambda row:row[0]),key=lambda row:row[0]):
            batch=list(g)
            roster,past=model.visible(tick)
            for _,seq,target,channel,query in batch:
                if not seq or len(roster)<2 or target not in roster:
                    continue
                # Inputs to the ranker are exclusively the prior workspace,
                # elapsed time, current event channel and redacted terms.
                rows=model.features(tick,channel,query)
                assert list(rows)==roster
                regular=sr.matrix(rows)
                assert regular.shape==(len(roster),len(sr.ALL))
                matrix.append(regular)
                if mode=='hold':
                    alternative=model.features(tick,channel,query,permutation=rng.permutation(len(past)))
                    x=sr.matrix(alternative)
                    n=len(sr.CONTENT)+len(sr.FREQUENCY)
                    assert np.array_equal(regular[:,:n],x[:,:n])
                    permuted.append(x[:,n:])
                # Only the local scorer sees the target and these slice flags.
                matched=[z for z in past if z.task==target]
                current.append(dict(user=item['actor'],repo=item['repo'],choices=len(roster),
                     answer=roster.index(target),tick=tick,channel=channel,n_terms=len(query),
                     no_exact=not any(tuple(query)==z.tokens for z in past),
                     gap=tick-matched[-1].when,prior_count=len(matched),
                     switched=roster[0]!=target,terminal=False))
            for _,seq,task,channel,query in batch:
                model.observe(sr.Visit(tick,task,channel,tuple(query)))
        if current:
            current[-1]['terminal']=True
            records.extend(current)
    assert len(records)==split['counts']['n']
    assert sum(r['terminal'] for r in records)==split['counts']['workspaces']
    f=RUN/f'{mode}.design.npz'
    payload={'X':np.concatenate(matrix).astype('float32'),
             'sizes':np.asarray([r['choices'] for r in records],dtype='uint8')}
    if permuted:
        payload['permuted']=np.concatenate(permuted).astype('float32')
    assert np.isfinite(payload['X']).all()
    if f.exists():
        with np.load(f,allow_pickle=False) as prev:
            assert set(prev.files)==set(payload) and all(np.array_equal(prev[k],v) for k,v in payload.items())
    else:
        np.savez_compressed(f,**payload)
    y=RUN/f'{mode}.evaluation.json'
    save(y,records)
    meta=dict(n=len(records),inputs=sha(src),features=sha(f),evaluation=sha(y),
              code=sha(Path(__file__)),model=sha(Path(sr.__file__)),done=now(),seconds=perf_counter()-start)
    dest=RUN/f'{mode}.features.json'
    if dest.exists():
        for name in ('done','seconds'):
            meta[name]=read(dest)[name]
    save(dest,meta)
    print(mode,payload['X'].shape,meta['seconds'],f.stat().st_size,sha(f),flush=True)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('dev','hold')
    collect(sys.argv[1])
