"""Five-fold, training-only model selection. Never use DialSim test answers."""
from collections import defaultdict
from itertools import product
from statistics import mean
from pathlib import Path
from time import perf_counter
import json,re,sys,unicodedata
if __package__:
    from . import raw_index as raw,ranking as rank
    from .common import *
else:
    import raw_index as raw, ranking as rank
    from common import *


def norm(s):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))


def contains(needle,text):
    return bool(needle) and f' {needle} ' in f' {text} '


def run(folder,labels):
    start=perf_counter()
    assert len(labels)==239
    train=read(folder/'friends.train.json')
    turns=raw.get_turns(folder,'friends')
    docs={m:norm(t['speaker']+' '+t['text']) for m,t in turns.items()}
    pos={k:i for i,k in enumerate(docs)}
    base,scores=raw.load(folder,'friends','train')
    assert all(q['id']==e['id'] and q['question']==question(e['prompt']) for q,e in zip(base,train,strict=True))
    gold=[norm(str(labels[str(r['id'])])) for r in base]
    def metric(i,order):
        found=[contains(gold[i],docs[m]) for m in order[:5]]
        return [int(any(found)),next((1/(i+1) for i,v in enumerate(found) if v),0.)]
    summary={}
    predictions={}
    def collect(key,i,order,trace):
        predictions.setdefault(key,{})[str(i)]=dict(predicted=order[:5],proxy=metric(i,order),active=trace)
    events=rank.histories(train,turns)
    for i,b in enumerate(base):
        collect('static',i,rank.weighted(b,pos,scores[i],{},0),0)
    # Shuffle was already fixed in data preparation. Each training ID is excluded
    # from its own fold; repeated question bodies remain as in the official split.
    for fold in range(5):
        use=[i for i in range(len(train)) if i%5!=fold]
        evaluate=[i for i in range(len(train)) if i%5==fold]
        for name,retention in product(events,[.98,.998]):
            state=rank.snapshot([events[name][i] for i in use],retention)
            for i in evaluate:
                bonus,_=rank.votes(state,'paired',base[i],pos)
                for gain in [.25,.5,1.,1.5]:
                    order=rank.weighted(base[i],pos,scores[i],bonus,gain)
                    collect(f'{name}/{retention}/{gain}',i,order,len(bonus))
    for key,rows in predictions.items():
        assert len(rows)==len(train)
        summary[key]=dict(hits=sum(r['proxy'][0] for r in rows.values()),
            mrr=mean(r['proxy'][1] for r in rows.values()),
            changed=sum(set(r['predicted'])!=set(predictions['static'][i]['predicted']) for i,r in rows.items()))
    best=max((k for k in summary if k!='static'),key=lambda k:(summary[k]['hits'],summary[k]['mrr'],
                                                              -summary[k]['changed']))
    return dict(recorded=now(),seconds=perf_counter()-start,n=239,summary=summary,best=best,
                metric='Training reference phrase in speaker or text of at least one of five sources. '
                       'Tie break by mean reciprocal rank then fewer set changes. This is not answer accuracy.',
                predictions=predictions)


if __name__=='__main__':
    from scripts.contextual_trial.prepare import OUT,getrows
    labels={str(r['test_idx']):json.loads(r['info'])['golden_answer']
            for r in getrows('friends','train',['test_idx','info'])}
    result=run(OUT,labels)
    write(OUT/'dev1.json',result)
    for k,v in result['summary'].items():
        print(k,v['hits'],round(v['mrr'],4),v['changed'])
    print(result['best'],result['seconds'])
