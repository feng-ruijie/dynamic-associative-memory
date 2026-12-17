"""Compare candidate policies only on Friends training folds. Draw no test conclusions here."""
from time import perf_counter
from collections import Counter
import json
from itertools import product
from statistics import mean

from . import develop,raw_index,ranking,prepare,events
from .common import *
from associative_memory.dialogue_window import neighborhoods,expand


def evaluate(folder):
    start=perf_counter()
    train=read(folder/'friends.train.json')
    turns=raw_index.get_turns(folder,'friends')
    pos={m:i for i,m in enumerate(turns)}
    docs=[develop.norm(t['speaker']+' '+t['text']) for t in turns.values()]
    neighborhoods_by_id=neighborhoods(turns)
    labels={r['test_idx']:develop.norm(json.loads(r['info'])['golden_answer'])
            for r in prepare.getrows('friends','train',['test_idx','info'])}
    base,scores=raw_index.load(folder,'friends','train')
    lookup={}
    for a in set(labels.values()):
        lookup[a]={m for m,i in pos.items() if develop.contains(a,docs[i])}
    gold=[lookup[labels[r['id']]] for r in train]
    policies=events.attribute(train,turns)
    policies.update(ranking.histories(train,turns))
    selections={}
    def add(key,i,order):
        selections.setdefault(key,{})[i]=order[:5]
    for i,b in enumerate(base):
        add('static',i,ranking.weighted(b,pos,scores[i],{},0))
    for fold in range(5):
        ids=[i for i in range(len(train)) if i%5!=fold]
        held=[i for i in range(len(train)) if i%5==fold]
        for name in policies:
            state=ranking.snapshot([policies[name][i] for i in ids],.998)
            for i in held:
                for mode in ['paired','frequency','shuffled']:
                    bonus,_=ranking.votes(state,mode,base[i],pos)
                    for gain in ([.25] if mode=='frequency' else [.5,1.,1.5]):
                        order=ranking.weighted(base[i],pos,scores[i],bonus,gain)
                        add(f'{name}/{mode}/{gain}',i,order)
    metrics={}
    for name,group in selections.items():
        assert len(group)==239
        m={}
        for radius in (0,1,3,6):
            ranks=[next((n for n,v in enumerate(expand(order,neighborhoods_by_id,5,radius),1)
                         if v in gold[i]),None) for i,order in group.items()]
            m[str(radius)]=dict(hits=sum(n is not None for n in ranks),mrr=mean(1/n if n else 0 for n in ranks))
        metrics[name]=m
    return dict(status='training only fivefold development proxy',elapsed=perf_counter()-start,time=now(),
                metric='Reference appears in one displayed speaker or utterance. Expand by radius on each side, '
                'no token packing in this diagnostic. This is not answer accuracy.',
                metrics=metrics,selected=selections)


if __name__=='__main__':
    r=evaluate(prepare.OUT)
    write(prepare.OUT/'dev2.json',r)
    for k,v in r['metrics'].items():
        if 'shuffled' in k:continue
        print(k,[u['hits'] for u in v.values()],round(v['3']['mrr'],3))
