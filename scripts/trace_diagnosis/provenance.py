"""Explain frozen evidence-pair scores. No new responses, no change to the history."""
from collections import Counter, defaultdict
from math import expm1, isclose
from time import perf_counter
from pathlib import Path
import json
import numpy as np
from scripts.trace_holdout import trial
from scripts.contextual_trial.common import read,question,now,digest
from scripts.contextual_trial.prepare import save
from .report import OUT,EXP,ROOT,prior


def explain(index,note,similarity,current):
    # Recover the maximal directed contribution, including the number of
    # independent request IDs and exact question bodies behind its endpoints.
    by_request=defaultdict(set)
    weights=defaultdict(dict)
    bodies={}
    values=index.link[note]
    for e in index.rows:
        bodies[e.request]=e.question
        for m,w in index.link[e.note].items():
            if m not in values:
                continue
            by_request[e.request].add(m)
            v=max(0.,(min(1.,similarity[e.request])-.65)/.35)**2
            v*=index.retention**(index.last-e.step)
            if v>0:
                weights[m][e.request]=max(weights[m].get(e.request,0.),v*w)
    pairs=[]
    owner=index._by_id[note].request
    for m,w in values.items():
        for n,v in values.items():
            if m==n:
                continue
            co=[k for k,s in by_request.items() if {m,n}<=s]
            assert len(co)==index.pair_counts[tuple(sorted((m,n)))]
            if len(co)<2:
                continue
            support={k:t for k,t in weights[n].items() if k!=owner}
            mass=sum(support.values())
            if mass<=0:
                continue
            pairs.append(dict(target=m,peer=n,event_count=len(co),distinct_bodies=len({bodies[q] for q in co}),
                    matched_body_events=sum(bodies[q]==current for q in co),events=co,
                    cue_support=support,
                    afferent_same_body_fraction=sum(t for k,t in support.items() if bodies[k]==current)/mass,
                    score=w*v*(-expm1(-mass))*(1.-1./len(co))))
    return max(pairs,key=lambda x:x['score'],default=None)


def run():
    start=perf_counter()
    rows=[]
    for ns in trial.CORPORA:
        old=prior.OUT
        test=read(old/(ns+'.test.json'))
        train=read(old/(ns+'.train.json'))
        turns=trial.raw.get_turns(old,ns)
        docs,bank=trial.graph(train,turns)
        vecs=np.load(old/(ns+'.npy'),mmap_mode='r',allow_pickle=False)[-300:]
        sims=vecs[len(train):]@vecs[:len(train)].T
        votes=read(OUT/ns/'verdict.json')
        for i,(q,a,b) in enumerate(zip(test,read(old/ns/'retrieval.json'),read(OUT/ns/'retrieval.json'),strict=True)):
            assert q['test_idx']==a['id']==b['id']
            similarity={str(x['id']):float(sims[i,j]) for j,x in enumerate(train)}
            body=question(q['input_prompt'])
            paths={}
            for m in ('static','rerank_only'):
                trace=a['arms'][m]['trace']
                n=trace['note']
                best=explain(bank,n,similarity,body)
                assert isclose(0. if best is None else best['score'],trace['features']['co_use'],abs_tol=1e-5)
                features=trace['features']
                direct=.4*features['query']+.6*features['response']
                paths[m]=dict(note=n,winner=best,static_score=direct,
                    activation=.1*features['active'],co_bonus=.06*features['co_use'],
                    total=direct+.1*features['active']+.06*features['co_use'])
            ballots={m:votes[t['key']] for m,t in b['arms'].items()}
            assert len({tuple(v['selected']) for v in b['arms'].values()})==1
            rows.append(dict(show=ns,id=q['test_idx'],body=body,paths=paths,ballots=ballots))
    trace=ROOT/'runs/dialsim-link-provenance-20261214'
    trace.mkdir(exist_ok=True)
    detail=trace/'links.json'
    save(detail,rows)
    summary={}
    for variant in ('static','direct_links','no_pairs','frequency','shuffled'):
        summary[variant]={}
        for mode in ('official','strict'):
            changed=[r for r in rows if r['ballots']['full_links'][mode]!=r['ballots'][variant][mode]]
            pairs=[r['paths']['rerank_only']['winner'] for r in changed]
            summary[variant][mode]=dict(changed=len(changed),
                distinct_bodies=len({(r['show'],r['body']) for r in changed}),
                locations=[[r['show'],r['id']] for r in changed],pair_active=sum(p is not None for p in pairs),
                all_support_same_body=sum(p is not None and p['afferent_same_body_fraction']>.999999 for p in pairs))
    s=dict(status='post-hoc attribution only',recorded=now(),seconds=perf_counter()-start,
           interpretation='Maximal co-use term for each archived winner; support masses are per request, '
           'excluding the note itself and all policy replicas from the same request. Compare against no_pairs '
           'for a controlled ablation. Does not prove transfer to unseen wording.',
           changes=summary,parent=digest(EXP),input_tokens=0,output_tokens=0,model_calls=0,build_calls=0,api_yuan=0,
           code=digest(Path(__file__)),artifacts={detail.relative_to(ROOT).as_posix():digest(detail)})
    dest=EXP.with_name('dialsim-link-provenance-20261214.json')
    if dest.exists():
        for k in ('recorded','seconds'):
            s[k]=read(dest)[k]
    save(dest,s)
    print(summary['no_pairs'],digest(dest))


if __name__=='__main__':
    run()
