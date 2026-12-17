"""Reconstruct selections locally from the frozen vectors, corpus and training history."""
from types import SimpleNamespace
from time import perf_counter
import numpy as np

from . import build, prepare, retrieve, infer

OUT=prepare.OUT
ROOT=prepare.ROOT


def check_hashes(mark):
    for k,h in build.read(OUT/mark)['hashes'].items():
        assert build.digest(OUT/k)==h,k


def verify():
    start=perf_counter()
    assert build.digest(OUT/'base.tar')=='9e3799bca300ec1a8936aafdd50275357f9d7a9f9efae9bdf9ef28e8f7a4fb53'
    for name in ('build','retrieve','weights'):
        assert (OUT/(name+'.exit')).read_text().strip()=='0'
    for p in [ROOT/'scripts/usage_bf16_build.py',ROOT/'associative_memory/cocitation.py',
              ROOT/'scripts/friends_bench/build.py',ROOT/'scripts/friends_bench/retrieve.py']:
        assert build.digest(OUT/p.name)==build.digest(p)
    for mod,h in [('budget','8efa411aa43a9f15697d04cac3fe83bdb93044cefd4fc536b5a49f72d13ee7fd'),
                  ('evidence','5af03f550ef3bc13bb9822a2c429d513f35b788758f9107521ace46dc93dce10'),
                  ('usage_study','2d8ed5ca179b42aece5883bacd85b5fcaed6b24fa670c0a539887a952b02de4b')]:
        assert build.digest(ROOT/'associative_memory'/(mod+'.py'))==h
    check_hashes('build.json')
    check_hashes('retrieval-sealed.json')
    spec,train,test=build.inputs(OUT)
    assert (train,test)==prepare.get_rows()
    turns,other=build.corpus(OUT)
    assert build.read(OUT/'turns.json')==turns and build.read(OUT/'nonspoken.json')==other
    ids=list(turns)
    docs={m:build.render(t) for m,t in turns.items()}
    enc=build.read(OUT/'build.json')
    assert enc['model']['dtype']=='torch.bfloat16' and enc['api_calls']==0
    logs=infer.lines(OUT/'embedding.jsonl')
    assert sorted(i for r in logs for i in r['idx'])==list(range(len(ids)+len(test)))
    assert max(max(r['input_tokens']) for r in logs)==enc['max_input']<=4096
    assert sum(sum(r['input_tokens']) for r in logs)==enc['input_tokens']
    cfg=SimpleNamespace(**spec['config'])
    states=retrieve.states(spec,train)
    assert states==build.read(OUT/'snapshots.json')
    graphs={s:{m:retrieve.adjacency(state[m],cfg.degree_cap) for m in ('usage','positive','shuffled')}
            for s,state in states.items()}
    vectors=np.load(OUT/'vectors.npy',allow_pickle=False)
    assert len(vectors)==len(ids)+len(test)
    assert np.isfinite(vectors).all() and np.max(abs(np.linalg.norm(vectors,axis=1)-1))<.0001
    seal=build.read(OUT/'retrieval-sealed.json')
    tok=retrieve.tokenizer_fingerprint()
    assert tok==seal['tokenizer']
    data=build.read(OUT/'retrieval.json')
    jobs={j['key']:j for j in build.read(OUT/'requests.json')}
    verified=set()
    logical=0
    for i,(q,r) in enumerate(zip(test,data,strict=True)):
        assert q['test_idx']==r['id']
        signal=vectors[:len(ids)]@vectors[len(ids)+i]
        base=retrieve.static_rank(build.body(q),ids,docs,signal,cfg)
        assert r['seeds']==base[2]
        assert list(r['arms'])==list(states)
        cache={}
        for step,arms in r['arms'].items():
            assert list(arms)==spec['arms']
            for m,x in arms.items():
                order,gain=retrieve.rank(base,m,graphs[step].get(m),states[step]['frequency'],cfg)
                assert x['boosts']==gain,(q['test_idx'],step,m)
                if tuple(order) not in cache:
                    cache[tuple(order)]=retrieve.pack(order,docs,cfg,tok)
                selected,ctx,count=cache[tuple(order)]
                assert selected==x['selected'] and count==x['tokens']<=cfg.context_tokens
                h=build.sha256(ctx.encode()).hexdigest()
                k=f"{r['id']}:{h}"
                assert k==x['key']
                assert jobs[k]==dict(id=r['id'],key=k,context=ctx,messages=retrieve.prompt(ctx,q['input_prompt']))
                if step=='0' or m=='static':
                    assert k==r['arms']['0']['static']['key']
                logical+=1
                verified.add(k)
    assert len(verified)==len(jobs)==seal['distinct']
    assert logical==seal['logical']==len(states)*len(test)*len(spec['arms'])
    return dict(selections=logical,requests=len(jobs),test=len(test),train=len(train),
                seconds=perf_counter()-start,time=build.now(),hash=build.digest(OUT/'retrieval-sealed.json'),
                verifier=build.digest(prepare.Path(__file__)))


if __name__=='__main__':
    result=verify()
    if not (OUT/'verified.json').exists():
        build.write(OUT/'verified.json',result)
    print(result)
