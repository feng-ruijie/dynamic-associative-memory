from collections import defaultdict, Counter
from statistics import mean
from itertools import product
from time import perf_counter
import numpy as np

if __package__:
    from . import raw_index as raw,events,ranking
    from .common import *
    from associative_memory.semantic_replay import SemanticReplay,rescore
else:
    import raw_index as raw,events,ranking
    from common import *
    from semantic_replay import SemanticReplay,rescore


class Scores:
    def __init__(self,pos,x):
        self.pos=pos
        self.x=x
    def __contains__(self,m):
        return m in self.pos
    def __getitem__(self,m):
        return float(self.x[self.pos[m]])


def augmented(q,similarity,history,scores,variant='full'):
    p=history.activate(similarity,scores,set(q['seeds']),degree=5,limit=3,
                       allow_unseeded=variant!='seeded')
    base=q['direct'].copy()
    for m in p:
        base[m]=scores[m]
    for m,v in q['adj'].items():
        base[m]=max(base.get(m,0.),v)
    return base,p


def apply(base,p,slots,gain):
    extra=rescore(base,p,k=5,slots=slots,gain=gain)
    order=sorted(base,key=lambda m:(-base[m]-extra.get(m,0.),m))
    return order,extra


def development(folder):
    from . import prepare,develop
    start=perf_counter()
    train=read(folder/'friends.train.json')
    turns=raw.get_turns(folder,'friends')
    pos={m:i for i,m in enumerate(turns)}
    corpus={m:develop.norm(t['speaker']+' '+t['text']) for m,t in turns.items()}
    labels={r['test_idx']:develop.norm(json.loads(r['info'])['golden_answer'])
            for r in prepare.getrows('friends','train',['test_idx','info'])}
    cases={}
    def add(k,i,chosen,cold):
        gold=labels[train[i]['id']]
        hit=[develop.contains(gold,corpus[m]) for m in chosen[:5]]
        cases.setdefault(k,{})[str(i)]=dict(test_idx=train[i]['id'],selected=chosen[:5],
                    hit=int(any(hit)),mrr=next((1/v for v,j in enumerate(hit,1) if j),0),cold=cold)
    matrix=np.load(folder/'questions.npy',allow_pickle=False)
    assert digest(folder/'questions.npy')=='84808a5e57dc0756d59eddbd03ff9f86a6b0258f6fb4ed14204c26af3a092fad'
    raw_rows,values=raw.load(folder,'friends','train')
    policies=ranking.histories(train,turns)
    policies.update(events.attribute(train,turns))
    for fold in range(5):
        ids=[i for i in range(len(train)) if i%5!=fold]
        test=[i for i in range(len(train)) if i%5==fold]
        for method,source in policies.items():
            h=SemanticReplay([source[j] for j in ids])
            for i in test:
                q=raw_rows[i]
                assert q['id']==train[i]['id']
                scores=Scores(pos,values[i])
                add('static',i,ranking.weighted(q,pos,values[i],{},0),0)
                for variant in ('seeded','full'):
                    base,paths=augmented(q,matrix[i,ids],h,scores,variant)
                    cold=sum(e['activation']=='history' for e in paths.values())
                    for slots,gain in product((1,2),(.25,.6,1.,1.5)):
                        order,bonus=apply(base,paths,slots,gain)
                        add(f'{method}/{variant}/{slots}/{gain}',i,order,cold)
    table={}
    for k,rows in cases.items():
        assert len(rows)==len(train)
        base=cases['static']
        table[k]=dict(hits=sum(v['hit'] for v in rows.values()),mrr=mean(v['mrr'] for v in rows.values()),
             cold=sum(bool(v['cold']) for v in rows.values()),
             changes=sum(set(v['selected'])!=set(base[i]['selected']) for i,v in rows.items()))
    print(table['static'])
    best={}
    for m in policies:
        option=max([k for k in table if k.startswith(m+'/full/')],key=lambda k:(table[k]['hits'],table[k]['mrr']))
        print(option,table[option],table[option.replace('/full/','/seeded/')])
        best[m]=option
    write(folder/'semantic-dev.json',dict(table=table,cases=cases,seconds=perf_counter()-start,
          time=now(),best=best,engine=digest(Path(__file__))))


if __name__=='__main__':
    from . import prepare
    development(prepare.OUT)
