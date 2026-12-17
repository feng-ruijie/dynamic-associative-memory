"""Replay all logged retrieval events. Query labels and test feedback are unavailable here."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import sys
import numpy as np

if __package__:
    from . import build
    from associative_memory.cocitation import CitationEvent,usage_edges
else:
    import build
    from cocitation import CitationEvent,usage_edges
from associative_memory.budget import count_tokens,tokenizer_fingerprint
from associative_memory.evidence import _bm25
from associative_memory.usage_study import rewired


def states(spec,train):
    cfg=SimpleNamespace(**spec['config'])
    history=[CitationEvent('friends',str(q['id']),q['question'],tuple(q['shown']),
              tuple(q['shown']) if q['first_score']==9 else ()) for q in train]
    snapshots={}
    for step in spec['snapshots']:
        events=history[:step]
        usage=usage_edges(events,cfg,'shown')
        positive=usage_edges(events,cfg,'cited')
        shuffled,check=rewired(usage,cfg.shuffle_seed,cfg.shuffle_attempts)
        counts=Counter(m for e in events for m in e.shown)
        assert sum(e['coactivation_count'] for e in usage)==10*step
        snapshots[str(step)]=dict(usage=usage,positive=positive,shuffled=shuffled,shuffle=check,
                                  frequency=dict(counts),positive_steps=sum(bool(e.cited) for e in events))
    return snapshots


def adjacency(edges,cap):
    linked=defaultdict(dict)
    for e in edges:
        a,b=e['node_lo'],e['node_hi']
        linked[a][b]=linked[b][a]=e['weight']
    return {m:sorted(v.items(),key=lambda x:(-x[1],x[0]))[:cap] for m,v in linked.items()}


def static_rank(query,ids,docs,cosine,cfg):
    # In the absence of generated metadata the raw and note vectors coincide.
    scores=dict.fromkeys(ids,0.)
    for weight,signal in ((.75,dict(zip(ids,cosine.tolist(),strict=True))),(.25,_bm25(query,docs))):
        for i,k in enumerate(sorted(ids,key=lambda m:(-signal[m],m)),1):
            if signal[k]>0:
                scores[k]+=weight*15/(14+i)
    direct=sorted(ids,key=lambda m:(-scores[m],m))[:48]
    seeds=[m for m in direct[:cfg.seed_k] if scores[m]>0]
    neighbors={}
    for m in seeds:
        session,i=m.split(':')
        for j in (int(i)-1,int(i)+1):
            v=session+':'+str(j)
            if v in scores:
                neighbors[v]=max(neighbors.get(v,0),.56*scores[m])
    return scores,direct,seeds,neighbors


def rank(base,arm,graph,frequency,cfg):
    scores,direct,seeds,neighbors=base
    boosted={}
    if arm=='frequency':
        peak=max(frequency.values(),default=0) or 1
        boosted={m:cfg.beta_usage*frequency[m]/peak for m in direct if frequency.get(m)}
    elif arm!='static':
        for seed in seeds:
            for m,w in graph.get(seed,[]):
                gain=cfg.beta_usage*scores[seed]*min(1.,w/cfg.max_weight)
                boosted[m]=max(boosted.get(m,0.),gain)
    values={m:scores[m]+boosted.get(m,0.) for m in set(direct)|boosted.keys()}
    for m,adj in neighbors.items():
        values[m]=max(values.get(m,0.),adj)
    return sorted(values,key=lambda m:(-values[m],m)),boosted


def pack(order,docs,cfg,tokenizer):
    selected=[]
    text=''
    for m in order:
        proposed='\n'.join(docs[v] for v in selected+[m])
        if len(proposed.encode())>cfg.context_bytes or count_tokens(proposed,tokenizer)>cfg.context_tokens:
            continue
        selected.append(m)
        text=proposed
        if len(selected)==cfg.top_k:
            break
    return selected,text,count_tokens(text,tokenizer)


def prompt(context,question):
    content=('Context:\n'+context+'\n\nUser: \n'+question+
             '\n\nBased on the context provided, respond naturally and appropriately to the user\'s input above.')
    return [dict(role='user',content=content)]


def retrieve(folder):
    start=perf_counter()
    spec,train,test=build.inputs(folder)
    cfg=SimpleNamespace(**spec['config'])
    assert (folder/'build.exit').read_text().strip()=='0'
    info=build.read(folder/'build.json')
    assert all(build.digest(folder/k)==v for k,v in info['hashes'].items())
    turns=build.read(folder/'turns.json')
    ids=list(turns)
    docs={k:build.render(t) for k,t in turns.items()}
    vectors=np.load(folder/'vectors.npy',allow_pickle=False)
    assert len(vectors)==len(ids)+len(test) and np.max(abs(np.linalg.norm(vectors,axis=1)-1))<.0001
    fingerprint=tokenizer_fingerprint()
    t=perf_counter()
    snapshots=states(spec,train)
    graphs={s:{m:adjacency(state[m],cfg.degree_cap) for m in ('usage','positive','shuffled')}
            for s,state in snapshots.items()}
    edge_seconds=perf_counter()-t
    build.write(folder/'snapshots.json',snapshots)
    rows=[]
    jobs={}
    for pos,q in enumerate(test):
        test_id=q['test_idx']
        t=perf_counter()
        cosine=vectors[:len(ids)]@vectors[len(ids)+pos]
        base=static_rank(build.body(q),ids,docs,cosine,cfg)
        cache={}
        ref=None
        variants={}
        for step,state in snapshots.items():
            variants[step]={}
            for name in spec['arms']:
                order,gain=rank(base,name,graphs[step].get(name),state['frequency'],cfg)
                k=tuple(order)
                if k not in cache:
                    cache[k]=pack(order,docs,cfg,fingerprint)
                selected,context,tokens=cache[k]
                h=sha256(context.encode()).hexdigest()
                if ref is None:
                    ref=h
                if step=='0' or name=='static':
                    assert h==ref
                key=f'{test_id}:{h}'
                req=dict(key=key,id=test_id,context=context,messages=prompt(context,q['input_prompt']))
                assert jobs.setdefault(key,req)==req
                variants[step][name]=dict(key=key,selected=selected,tokens=tokens,boosts=gain)
        rows.append(dict(id=test_id,arms=variants,seeds=base[2],seconds=perf_counter()-t))
        if len(rows)%10==0:
            print('retrieved',len(rows),'unique jobs',len(jobs),flush=True)
    build.write(folder/'retrieval.json',rows)
    build.write(folder/'requests.json',list(jobs.values()))
    n=len(spec['snapshots'])*len(test)*len(spec['arms'])
    build.write(folder/'retrieval-sealed.json',dict(time=build.now(),logical=n,distinct=len(jobs),
              tokenizer=fingerprint,seconds=perf_counter()-start,edge_seconds=edge_seconds,
              hashes={k:build.digest(folder/k) for k in ('build.json','protocol.json','train.json','test.json',
                   'snapshots.json','requests.json','retrieval.json','cocitation.py','retrieve.py')}))
    print('sealed',len(rows),n,len(jobs),flush=True)


if __name__=='__main__':
    retrieve(Path(sys.argv[1]).resolve())
