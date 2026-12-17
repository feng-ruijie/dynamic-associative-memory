"""Verify locked inputs, ranking, packing, and holdout isolation, without any model calls."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np

from . import trial
from scripts.contextual_trial import prepare,raw_index
from scripts.contextual_trial.common import read, digest, now, question, prompt
from associative_memory.budget import count_tokens,tokenizer_fingerprint

ROOT=prepare.ROOT
OUT=ROOT/'runs/dialsim-trace-holdout-20261214'
LOCK='87fddcf14affb8d3e1a99befb8e01c1000b348bfa7060caa0b8ea00a1aba72cf'
INPUTS='e27cd6c508e910aad9c06e57ad317d2213ce916afd935668e199a19414990a54'
RETRIEVAL='af819c11aca63446a9177850fa8f62d158a2756af07d0c2de6fee213e8d7e1d7'


def check():
    start=perf_counter()
    assert digest(OUT/'lock.json')==LOCK
    assert digest(OUT/'holdout-inputs.tar')==INPUTS and digest(OUT/'retrieval.tar.xz')==RETRIEVAL
    lock=read(OUT/'lock.json')
    assert all(lock[k]==v for k,v in trial.definition().items())
    assert all(digest(OUT/f)==h for f,h in lock['modules'].items())
    assert digest(OUT/'manifest.json')==lock['data_sha']
    for file in [Path(trial.__file__),ROOT/'associative_memory/trace_rank.py',
                 ROOT/'scripts/contextual_trial/grade.py',ROOT/'scripts/contextual_trial/generate.py']:
        assert digest(file)==lock['modules'][file.name]
    tok=tokenizer_fingerprint()
    assert tok==lock['tokenizer']
    results={}
    for ns in trial.CORPORA:
        d=OUT/ns
        assert (OUT/f'retrieve_{ns}.exit').read_text().strip()=='0'
        assert digest(d/'plan.json')==LOCK
        freeze=read(d/'sealed.json')
        assert lock['registered']<freeze['time']
        assert all(digest(d/k)==h for k,h in freeze['hashes'].items())
        train,test=prepare.inputs(ns)
        assert train==read(OUT/f'{ns}.train.json') and test==read(OUT/f'{ns}.test.json')
        assert all(set(q)=={'test_idx','input_prompt'} for q in test)
        assert len(train)+len(test)==300 and len(test)==freeze['n']
        assert read(d/'pending.json')==read(d/'requests.json') and not read(d/'reused.json')
        for k,h in lock['inputs'][ns]['build'].items():
            assert h==digest(OUT/k)
        assert digest(OUT/(ns+'.reply.npy'))==lock['inputs'][ns]['replies']
        turns=raw_index.get_turns(OUT,ns)
        ids=list(turns)
        mat=np.load(OUT/f'{ns}.npy',mmap_mode='r',allow_pickle=False)
        dense=np.load(OUT/f'{ns}.similarity.npy',allow_pickle=False)
        assert mat.shape[0]==len(ids)+300 and dense.shape==(300,len(ids))
        assert np.isfinite(mat).all() and np.max(np.abs(np.linalg.norm(mat,axis=1)-1.))<.0001
        assert np.max(np.abs(mat[-300:]@mat[:-300].T - dense)) < 1.e-5
        sims=mat[-len(test):]@mat[len(ids):len(ids)+len(train)].T
        reply=np.load(OUT/f'{ns}.reply.npy',allow_pickle=False)[-len(test):]
        bank,index=trial.graph(train,turns)
        assert list(bank)==read(OUT/f'{ns}.reply.json')['ids']
        assert all(row.request in {str(x['id']) for x in train} for row in index.rows)
        search=raw_index.RawIndex(turns)
        requests={x['key']:x['messages'] for x in read(d/'requests.json')}
        seen=set()
        checked=0
        rows=read(d/'retrieval.json')
        for i,(q,r) in enumerate(zip(test,rows,strict=True)):
            idx=q['test_idx']
            assert idx==r['id'] and list(r['arms'])==list(trial.ARMS)
            body=question(q['input_prompt'])
            raw=dense[i-len(test)]
            direct,seeds,adj,_=search.score(body,raw)
            base=direct.copy()
            for m,v in adj.items():
                base[m]=max(v,base.get(m,0))
            first=sorted(base,key=lambda m:(-base[m],m))[:5]
            assert first==r['first'] and seeds==r['seeds']
            rel=dict(zip(ids,raw.tolist(),strict=True))
            days=trial.temporal.dates(body)
            assert days==r['dates']
            datepool=sorted([m for m,t in turns.items() if t['date'] in days and m not in first],
                            key=lambda m:(-rel[m],m))[:30]
            assert datepool==r['by_date']
            qsim={str(x['id']):float(sims[i,j]) for j,x in enumerate(train)}
            nsim={k:float(reply[i,j]) for j,k in enumerate(bank)}
            for arm,entry in r['arms'].items():
                saved=entry['trace']
                if arm!='temporal':
                    result=index.retrieve(qsim,nsim,seeds,mode=arm,protected=first,limit=4,relevance=rel)
                    assert result['note']==saved['note'],(ns,idx,arm,'winner')
                    assert [x[0] for x in saved['sources']]==[x[0] for x in result['sources']],(ns,idx,arm,'sources')
                    assert abs(result['ranking'][0][0]-saved['ranking'][0][0])<1e-5
                else:
                    assert saved==dict(note=None,sources=[])
                selected,ctx,n=trial.assemble(turns,first,datepool,bank.get(saved['note']),
                    [v[0] for v in saved['sources']],tok)
                assert n==entry['tokens']<=2000 and len(ctx.encode())<=16000
                assert selected==entry['selected'] and selected[:5]==first
                key=str(idx)+':'+hashlib.sha256(ctx.encode()).hexdigest()
                assert key==entry['key'] and prompt(ctx,q['input_prompt'])==requests[key]
                seen.add(key)
                checked+=1
        assert seen==requests.keys() and len(seen)==freeze['jobs']
        results[ns]=dict(n_train=len(train),n_test=len(test),requests=len(seen),slots=checked,
                         bank=len(bank),edges=len(index.pair_counts),seal=digest(d/'sealed.json'))
        print(ns,results[ns],flush=True)
    assert sum(x['slots'] for x in results.values())==726
    return dict(recorded=now(),seconds=perf_counter()-start,results=results,
                script=digest(Path(__file__)),lock=LOCK)


if __name__=='__main__':
    assert __debug__
    result=check()
    if (OUT/'verified.json').exists():
        assert result['results']==read(OUT/'verified.json')['results']
    else:
        prepare.save(OUT/'verified.json',result)
    print('Verified',result['seconds'])
