"""Structural test of joint recall on sealed training folds, not test outcomes."""
from collections import Counter, defaultdict
from itertools import product
from statistics import mean
from time import perf_counter
from pathlib import Path
import json
import numpy as np

from associative_memory.trace_rank import Use,TraceIndex
from scripts.contextual_trial import episode,raw_index,prepare,temporal,develop
from scripts.contextual_trial.common import question,render,read,now,write,digest

D=prepare.OUT
MODEL=('query','response','quality','active','co_use','frequency')


def observations(train,turns):
    by_session=defaultdict(list)
    for m,t in turns.items():
        by_session[t['session']].append(m)
    docs,_=episode.notes(train,turns)
    records=[]
    for i,r in enumerate(train):
        for name,view in r['logs'].items():
            key=f"H{r['id']}/{name}"
            if key not in docs:
                continue
            ids=view['shown']
            if name.endswith('_dialog'):
                ids=[m for sid in ids for m in by_session[sid]]
            records.append(Use(str(r['id']),i,key,question(r['prompt']),docs[key],tuple(ids)))
    assert list(docs)==[e.note for e in records]
    return docs,records


def score(v,w):
    return sum(v[k]*a for k,a in zip(MODEL,w,strict=True))


def dev():
    start=perf_counter()
    train=read(D/'friends.train.json')
    turns=raw_index.get_turns(D,'friends')
    qs=np.load(D/'questions.npy',allow_pickle=False)
    ns=np.load(D/'friends.reply.npy',allow_pickle=False)
    docs,records=observations(train,turns)
    contents={m:r['speaker']+' '+r['text'] for m,r in turns.items()}
    labels={r['test_idx']:develop.norm(json.loads(r['info'])['golden_answer'])
            for r in prepare.getrows('friends','train',['test_idx','info'])}
    rows,_=raw_index.load(D,'friends','train')
    details=[]
    for fold in range(5):
        tr=[e for e in records if e.step%5!=fold]
        index=TraceIndex(contents,tr)
        for i in range(fold,len(train),5):
            target=labels[train[i]['id']]
            q={str(r['id']):float(qs[i,j]) for j,r in enumerate(train)}
            notes={k:float(ns[i,j]) for j,k in enumerate(docs)}
            features=index.signals(q,notes,rows[i]['seeds'])
            shuffled=index.signals(q,notes,rows[i]['seeds'],shuffle=283)
            correct=[k for k in features if develop.contains(target,develop.norm(docs[k]))]
            details.append(dict(id=train[i]['id'],features=features,shuffled=shuffled,correct=correct))
    def stats(weights,source='features'):
        hit=Counter()
        for e in details:
            f=e[source]
            ranked=sorted(f,key=lambda k:(-score(f[k],weights),k))
            for n in (1,2,3):
                hit[str(n)]+=int(bool(set(ranked[:n])&set(e['correct'])))
        return dict(weights=weights,proxy=dict(hit))
    results={}
    for q,quality in product((.4,.7,.9),(0,.025,.1)):
        x=[q,1-q,quality,0,0,0]
        results[str(x)]=stats(x)
    best=max(results.values(),key=lambda s:sum(s['proxy'].values()))
    a=best['weights']
    for gain,field in product((.01,.03,.06,.1,.25),(3,4,5)):
        weights=a.copy()
        weights[field]=gain
        results[str(weights)]=stats(weights)
        if field!=5:
            results['shuffled'+str(weights)]=stats(weights,'shuffled')
    print('static',best)
    for k,v in results.items():
        if k.startswith('shuffled') or not any(v['weights'][3:]):
            continue
        print(v['weights'][3:],v['proxy'],results.get('shuffled'+k,{}).get('proxy'))
    write(D/'trace-dev.json',dict(status='training-only response relevance diagnostic',time=now(),
          seconds=perf_counter()-start,results=results,details=details,
          source=digest(Path(__file__)),ranker=digest(prepare.ROOT/'associative_memory/trace_rank.py')))


if __name__=='__main__':
    dev()
