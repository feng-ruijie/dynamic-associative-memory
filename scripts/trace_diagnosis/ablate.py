"""Ablation after original lock. Same historical note pool, no extra raw turns."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
if __package__:
    from scripts.trace_holdout import trial
    from scripts.contextual_trial.common import *
else:
    import trial
    from common import *


OLD='dialsim-trace-holdout-20261214'
CACHE='contextual-usage-20261214'
ARMS=('static','direct_links','no_pairs','frequency','shuffled','full_links')


def select(index,similarity,reply,seeds):
    """Suppress contributions, not records. Keep similarity weights fixed."""
    original=index.retrieve(similarity,reply,seeds,mode='rerank_only')
    base=index.retrieve(similarity,reply,seeds,mode='static')
    freq=index.retrieve(similarity,reply,seeds,mode='frequency',limit=0)
    shuffled=index.retrieve(similarity,reply,seeds,mode='shuffled',limit=0)
    no_pairs=Counter(index.pair_counts)
    try:
        # Cues can still vote for a single item, but no propagation between peers.
        index.pair_counts=Counter()
        single=index.retrieve(similarity,reply,seeds,mode='rerank_only')
    finally:
        index.pair_counts=no_pairs
    static=index.signals(similarity,reply,seeds)
    def direct(m):
        f=static[m]
        individual=max((w*seeds.get(mid,0.) for mid,w in index.link[m].items()),default=0.)
        return .4*f['query']+.6*f['response']+.10*individual
    nearest=min(index.ids,key=lambda k:(-direct(k),k))
    return dict(static=base['note'],direct_links=nearest,no_pairs=single['note'],
                frequency=freq['note'],shuffled=shuffled['note'],full_links=original['note'])


def derive(out,ns):
    start=perf_counter()
    d=out/ns
    old=out.parent/OLD
    src=old/ns
    cache=out.parent/CACHE
    if not (cache/(ns+'.txt')).exists():
        cache=old
    turns=trial.raw.get_turns(cache,ns)
    test=read(old/f'{ns}.test.json')
    train=read(old/f'{ns}.train.json')
    docs,index=trial.graph(train,turns)
    assert list(docs)==read(cache/f'{ns}.reply.json')['ids']
    questions=np.load(cache/f'{ns}.npy',mmap_mode='r')[-300:]
    sims=questions[len(train):]@questions[:len(train)].T
    observed=np.load(cache/f'{ns}.reply.npy')[-len(test):]
    old_rows=read(src/'retrieval.json')
    tok=trial.tokenizer_fingerprint()
    jobs={}
    rows=[]
    for i,(q,row) in enumerate(zip(test,old_rows,strict=True)):
        qs={str(r['id']):float(sims[i,j]) for j,r in enumerate(train)}
        rs={k:float(observed[i,j]) for j,k in enumerate(docs)}
        chosen=select(index,qs,rs,row['seeds'])
        variants={}
        packs={}
        for arm,m in chosen.items():
            if arm in ('static','full_links','frequency','shuffled'):
                prior=row['arms']['rerank_only' if arm=='full_links' else arm]
                assert m==prior['trace']['note']
            if m not in packs:
                packs[m]=trial.assemble(turns,row['first'],row['by_date'],docs[m],[],tok)
            sel,ctx,cost=packs[m]
            key=str(row['id'])+':'+sha256(ctx.encode()).hexdigest()
            if arm in ('static','full_links'):
                assert key==prior['key']
            message=dict(key=key,messages=prompt(ctx,q['input_prompt']))
            assert jobs.setdefault(key,message)==message
            variants[arm]=dict(key=key,note=m,selected=sel,tokens=cost)
        rows.append(dict(id=row['id'],arms=variants))
    existing=read(src/'complete.json')
    used={k:v for k,v in existing.items() if k in jobs}
    assert all(r['messages']==jobs[k]['messages'] for k,r in used.items())
    pending=[r for k,r in jobs.items() if k not in used]
    return rows,list(jobs.values()),used,pending,perf_counter()-start


def main(out):
    old=out.parent/OLD
    plan=dict(time=now(),status='post-hoc diagnosis',arms=ARMS,engine=digest(Path(__file__)),
              mechanism='Never add extra raw sources. Keep previous question and answer similarity scores plus '
              'same note budget. Direct_links removes contributions from all other requests. No_pairs removes '
              'only the repeated-pair term and neighbor activation. Shuffling and frequency change note choice only.',
              reference=digest(old/'lock.json'),test_labels='Original tested set; no model selection or new generalization claims.')
    write(out/'plan.json',plan)
    for ns in trial.CORPORA:
        d=out/ns
        d.mkdir()
        write(out/(ns+'.test.json'),read(old/(ns+'.test.json')))
        rows,jobs,used,pending,elapsed=derive(out,ns)
        for name,obj in [('plan',plan),('retrieval',rows),('requests',jobs),('reused',used),('pending',pending)]:
            write(d/(name+'.json'),obj)
        write(d/'sealed.json',dict(time=now(),seconds=elapsed,n=len(rows),jobs=len(jobs),
              hashes={k:digest(d/k) for k in ('plan.json','pending.json','requests.json','reused.json','retrieval.json')}))
        print(ns,'jobs',len(jobs),'new',len(pending),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
