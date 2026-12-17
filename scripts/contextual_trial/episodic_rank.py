"""Compare content-only indexing of past replies with co-activation using the same pool."""
from collections import Counter
from time import perf_counter
import numpy as np
if __package__:
    from .common import *
    from . import raw_index as raw,episode,ranking,switches
    from associative_memory.contextual_usage import ContextualUsage, combine
    from associative_memory.evidence import _bm25
else:
    from common import *
    import raw_index as raw, episode, ranking, switches
    from contextual_usage import ContextualUsage, combine
    from associative_memory.evidence import _bm25


def score_notes(q,notes,scores,raw_dense,lex,order):
    # Each note gets its true reciprocal rank relative to both the corpus and
    # available experience bank. Do not build an index with future notes.
    names=set(notes)
    dense={m:scores[order[m]] for m in names}
    lexical=_bm25(q,notes)
    merged=dict.fromkeys(names,0.)
    for weight,values,prior in ((.75,dense,raw_dense),(.25,lexical,lex)):
        for i,m in enumerate(sorted(values,key=lambda j:(-values[j],j)),1):
            v=values[m]
            if v>0:
                rank=i+len(prior)-np.searchsorted(prior,v,side='left')
                merged[m]+=weight*15/(14+rank)
    return merged


def combine_scores(raw_base,extra):
    # The original raw-turn list is retained as a channel. The scores for
    # notes use their ranks among all available documents (never rank a note
    # highly just because the history is short).
    base=raw_base['direct']|extra
    return base


def select(values,note_ids,limit):
    chosen=[]
    used=0
    for m in sorted(values,key=lambda m:(-values[m],m)):
        if m in note_ids:
            if used>=limit:
                continue
            used+=1
        chosen.append(m)
        if len(chosen)==5:
            break
    return chosen


def activation(history,base,raw_scores,raw_pos,note_scores,mode):
    q=base['question']
    class Lookup:
        def __contains__(self,m):
            return m in note_scores or m in raw_pos
        def __getitem__(self,m):
            return note_scores[m] if m in note_scores else float(raw_scores[raw_pos[m]])
    seeds=base['seeds']
    paths=history.paths(q,seeds,Lookup(),5)
    if mode=='both':
        missing=history.recall_pairs(q,seeds,Lookup(),5,3)
        for m,hops in missing.items():
            if m not in paths:
                paths[m]=hops
    return {m:combine(hops) for m,hops in paths.items()},paths


def candidates(folder,ns,part,folds=1):
    train=read(folder/f'{ns}.train.json')
    turns=raw.get_turns(folder,ns)
    pos={m:i for i,m in enumerate(turns)}
    docs,events=episode.notes(train,turns)
    order={m:i for i,m in enumerate(docs)}
    raw_sim=np.load(folder/f'{ns}.similarity.npy',mmap_mode='r')
    notes_sim=np.load(folder/f'{ns}.reply.npy',mmap_mode='r')
    rows,raw_scores=raw.load(folder,ns,part)
    assert raw_sim.shape[1]==len(turns) and notes_sim.shape[1]==len(docs)
    offset=0 if part=='train' else len(train)
    index=raw.RawIndex(turns)
    for f in range(folds):
        ev=[e for j,e in enumerate(events) if part!='train' or j%folds!=f]
        allowed={s for e in ev for s in e.shown if s in docs}
        notes={m:docs[m] for m in sorted(allowed)}
        snap=ranking.snapshot(ev,.998)
        for i in range(f,len(rows),folds):
            q=rows[i]
            lexical=np.zeros(len(turns))
            for term in sorted(set(raw._terms(q['question']))):
                hits=index.index.get(term,())
                idf=raw.log1p((index.size-len(hits)+.5)/(len(hits)+.5))
                for k,count in hits:
                    lexical[k]+=idf*count*2.2/(count+index.norm[k])
            add=score_notes(q['question'],notes,notes_sim[i+offset],np.sort(raw_sim[i+offset]),
                            np.sort(lexical),order)
            static=combine_scores(q,add)
            for m,w in q['adj'].items():
                static[m]=max(static.get(m,0.),w)
            actions={}
            for mode in ('paired','both','shuffle'):
                history=snap['shuffled' if mode=='shuffle' else 'paired']
                actions[mode]=activation(history,q,raw_scores[i],pos,add,'both' if mode=='shuffle' else mode)
            yield i,q,static,actions,notes


def scores(base,bonus,gain):
    return {m:v+gain*bonus.get(m,0.) for m,v in base.items()}


def evaluate(folder,labels):
    from .develop import norm,contains
    start=perf_counter()
    turns=raw.get_turns(folder,'friends')
    doc={m:norm(t['speaker']+' '+t['text']) for m,t in turns.items()}
    groups={}
    for i,q,static,actions,notes in candidates(folder,'friends','train',5):
        answer=labels[q['id']]
        for limit in (1,2,5):
            for mode in ['static','paired','both','shuffle']:
                for gain in ([0] if mode=='static' else [.25,.6,1.,1.5]):
                    bonus={} if mode=='static' else actions[mode][0]
                    chosen=select(scores(static,bonus,gain),notes,limit)
                    marked=[contains(answer,norm(notes[m]) if m in notes else doc[m]) for m in chosen]
                    key=f'{limit}/{mode}/{gain}'
                    groups.setdefault(key,{})[str(i)]=dict(id=q['id'],selected=chosen,
                        hit=any(marked),mrr=next((1/j for j,v in enumerate(marked,1) if v),0.))
    table={}
    for k,g in groups.items():
        assert len(g)==239
        table[k]=dict(hits=sum(x['hit'] for x in g.values()),mrr=sum(x['mrr'] for x in g.values())/len(g),
                      notes=sum(sum(m.startswith('H') for m in x['selected']) for x in g.values()))
    return dict(finished=now(),seconds=perf_counter()-start,table=table,groups=groups)


if __name__=='__main__':
    from . import prepare,develop
    labels={r['test_idx']:develop.norm(json.loads(r['info'])['golden_answer'])
            for r in prepare.getrows('friends','train',['test_idx','info'])}
    result=evaluate(prepare.OUT,labels)
    write(prepare.OUT/'dev3.json',result)
    for k,v in result['table'].items():
        print(k,v['hits'],round(v['mrr'],3),v['notes'])
