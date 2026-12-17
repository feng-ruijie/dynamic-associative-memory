"""Paired ablation of historical recall and budget-boundary promotion."""
from collections import defaultdict
from itertools import combinations
from statistics import mean
from time import perf_counter
import math,sys
from types import SimpleNamespace
if __package__:
    from . import raw_index as raw
    from .common import *
    from associative_memory.contextual_usage import ContextualUsage, Selection, promote
else:
    import raw_index as raw
    from common import *
    from contextual_usage import ContextualUsage, Selection, promote
from associative_memory.usage_study import rewired


class Replay:
    def __init__(self,train,retention=.98):
        events=[Selection(str(row['id']),question(row['prompt']),tuple(row['logs']['embedder']['shown']))
                for row in train]
        self.history=ContextualUsage(events,retention=retention)
        self.counts=defaultdict(int)
        weights={}
        for i,e in enumerate(events):
            for m in e.shown:
                self.counts[m]+=1
            for k in combinations(sorted(e.shown),2):
                value,last=weights.get(k,(0.,i))
                weights[k]=min(1.,value*retention**(i-last)+.1),i
        self.edges=[dict(node_lo=a,node_hi=b,weight=w*retention**(len(events)-1-step))
                    for (a,b),(w,step) in sorted(weights.items())]
        self.graph=self.neighbors(self.edges)

    @staticmethod
    def neighbors(edges):
        graph=defaultdict(list)
        for e in edges:
            for first,second in [('node_lo','node_hi'),('node_hi','node_lo')]:
                graph[e[first]].append((e[second],e['weight']))
        return {m:sorted(x,key=lambda r:(-r[1],r[0]))[:5] for m,x in graph.items()}

    def activate(self,q,scores,pos,k):
        seeds=q['seeds']
        standard={}
        for anchor,relevance in seeds.items():
            for m,w in self.graph.get(anchor,()):
                standard[m]=max(standard.get(m,0.),w*relevance)
        class Lookup:
            def __contains__(self,m):return m in pos
            def __getitem__(self,m):return float(scores[pos[m]])
        extra=self.history.recall_pairs(q['question'],seeds,Lookup(),5,k)
        novel={m:max(p['contribution'] for p in votes) for m,votes in extra.items()}
        both=standard.copy()
        for m,w in novel.items():
            both[m]=max(both.get(m,0.),w)
        return standard,both,extra


def rank(q,scores,pos,votes,beta,slots):
    baseline=q['direct'].copy()
    for m in votes:
        baseline[m]=float(scores[pos[m]])
    for m,w in q['adj'].items():
        baseline[m]=max(baseline.get(m,0.),w-beta*votes.get(m,0))
    extra=promote(baseline,votes,k=5,slots=slots,beta=beta,learning_rate=.1)
    values={m:v+beta*votes.get(m,0.)+extra.get(m,0.) for m,v in baseline.items()}
    order=sorted(values,key=lambda m:(-values[m],m))
    return order,extra


def development(folder):
    from .prepare import getrows
    from .develop import norm,contains
    start=perf_counter()
    train=read(folder/'friends.train.json')
    labels={r['test_idx']:norm(json.loads(r['info'])['golden_answer'])
            for r in getrows('friends','train',['test_idx','info'])}
    turns=raw.get_turns(folder,'friends')
    docs={m:norm(t['speaker']+' '+t['text']) for m,t in turns.items()}
    pos={m:i for i,m in enumerate(turns)}
    rows,scores=raw.load(folder,'friends','train')
    candidates={}
    def check(name,i,order,extra=None,events=None):
        target=labels[rows[i]['id']]
        hits=[contains(target,docs[m]) for m in order[:5]]
        candidates.setdefault(name,{})[str(i)]=dict(idx=rows[i]['id'],chosen=order[:5],hit=int(any(hits)),
            mrr=next((1/(k+1) for k,v in enumerate(hits) if v),0.),bonus=extra or {},via_history=list(events or {}))
    for fold in range(5):
        prior=[e for i,e in enumerate(train) if i%5!=fold]
        subset=[i for i,r in enumerate(train) if i%5==fold]
        for retention in [.98,.998]:
            replay=Replay(prior,retention)
            for i in subset:
                q=rows[i]
                check('static',i,rank(q,scores[i],pos,{},0.,0)[0])
                for k in (0,1,3):
                    standard,both,novel=replay.activate(q,scores[i],pos,k)
                    for beta in (.25,.5,1.):
                        for slots in (0,1,2):
                            order,extra=rank(q,scores[i],pos,both,beta,slots)
                            check(f'{retention}/{k}/{beta}/{slots}',i,order,extra,novel)
    table={}
    for name,group in candidates.items():
        base=candidates['static']
        table[name]=dict(hits=sum(r['hit'] for r in group.values()),mrr=mean(r['mrr'] for r in group.values()),
            up=sum(r['hit']>base[k]['hit'] for k,r in group.items()),
            down=sum(r['hit']<base[k]['hit'] for k,r in group.items()),
            changed=sum(set(r['chosen'])!=set(base[k]['chosen']) for k,r in group.items()),
            activated=sum(bool(r['via_history']) for r in group.values()),
            promoted=sum(bool(r['bonus']) for r in group.values()))
    best=max((k for k in table if k!='static' and k.split('/')[1]!='0' and k[-1]!='0'),
             key=lambda k:(table[k]['hits'],table[k]['mrr'],-table[k]['down']))
    lock=dict(time=now(),seconds=perf_counter()-start,metric='training-only 5-fold exact phrase proxy; raw displayed '
              'turns, no responses. Pick a joint policy by hits, MRR then fewer losses.',best=best,table=table,
              selected=candidates,code=digest(Path(__file__)))
    write(folder/'dev_switches.json',lock)
    print('best',best)
    for name in ['static','0.98/0/0.25/0','0.98/1/0.25/0','0.98/0/0.25/1','0.98/1/0.25/1',best]:
        print(name,table[name])


if __name__=='__main__':
    development(Path(sys.argv[1]).resolve())
