"""One-shot test on two corpora after development on Friends, no test answers here."""
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from collections import defaultdict
import sys
import json
import numpy as np

from associative_memory.budget import tokenizer_fingerprint, count_tokens
if __package__:
    from associative_memory.trace_rank import TraceIndex, Use
    from scripts.contextual_trial import raw_index as raw, temporal, episode
    from scripts.contextual_trial.common import *
else:
    from trace_rank import TraceIndex, Use
    import raw_index as raw, temporal, episode
    from common import *

CORPORA=('bigbang','theoffice')
ARMS=('temporal','static','frequency','shuffled','rerank_only','paired')
CAP=2000


def definition():
    return dict(fit='Friends train folds, lexical coverage of recorded answers. No holdout outcome tuning.',
        primary='paired minus static, absolute percentage point change in blinded DialSim answer accuracy '
        'pooled over all 121 IDs. Estimate uncertainty by resampling question bodies within show. Also report '
        'per-show, novel/seen, equal-body, individual paired changes and strict grading. No pooling of arms.',
        success='At least +5 points, positive paired evidence and stronger than marginal-frequency and permuted '
        'links. The temporal-only benchmark is an additional reference. No selection of a winning treatment ex post.',
        holdout=list(CORPORA), arms=list(ARMS), transfer='No previous scoring on these show IDs. All official '
        'training and test IDs preserved. Prior data schema, repeated bodies, training signals, retrieval traces '
        'and test prompt statistics inspected. Not a holdout of question text or a novel-user claim.',
        controls='Static and active arms have identical original turns and pre-recorded experience pool. '
        'Static ranks historical questions and replies by semantic similarity. Frequency gives credit to '
        'frequent sources without query binding. Shuffled preserves support slates and their multiplicities '
        'but permutes correspondence to experience notes. Rerank_only changes note retrieval only. '
        'Temporal only gives all context to raw turns, includes any explicit date in the question.',
        protocol='MemoryBench-Full DialSim experimental adaptation. Five policy views per training event, '
        'not five independent events. Score-9, non-refusal first replies indexed equally across the four '
        'history controls and treatment. Prompts and visible turns never include standard answers as inputs. '
        'The original corpus is fully available, no time cut. Identical prompts within one ID share inference.',
        config=dict(cap_tokens=CAP,cap_bytes=16000,top_direct=5,extra_limit=30,max_linked=4,
                    shuffle_seed=283,retention=.998,history_weights=[.4,.6],active=.10,co_use=.06,
                    minimum_relative_cosine=.65,source_gain=.20,minimum_query_similarity=.67,
                    reader='Qwen3.5-4B BF16',grading='Qwen3.8-27B BF16, official prompt plus strict audit',
                    reader_limit=2048,judge_limit=1024,total_limit=16000,greedy=True,thinking=False,
                    bootstrap_seed=20261214,replicates=10000,paid_api=False))


def register(folder,cache):
    manifest=read(cache/'manifest.json')
    assert manifest['dataset']=='ff445ac92148b04d6ba15f16a267239838de1ee8'
    versions={}
    for ns in CORPORA:
        tr=read(folder/f'{ns}.train.json')
        te=read(folder/f'{ns}.test.json')
        assert all(set(x)=={'test_idx','input_prompt'} for x in te)
        assert len(tr)+len(te)==len({r['id'] for r in tr}|{r['test_idx'] for r in te})==300
        assert len(te)==(61 if ns=='bigbang' else 60)
        for name in (ns+'.train.json',ns+'.test.json'):
            assert digest(folder/name)==manifest['inputs'][name]
        assert not (folder/ns/'refs.json').exists()
        a=read(cache/f'{ns}.build.json')
        b=read(cache/f'{ns}.reply.json')
        assert all(digest(cache/k)==v for k,v in a['hashes'].items())
        assert digest(cache/(ns+'.reply.npy'))==b['vectors']
        versions[ns]=dict(build=a['hashes'],replies=b['vectors'],n_train=len(tr),n_test=len(te))
    write(folder/'lock.json',dict(**definition(),registered=now(),inputs=versions,
             modules={p.name:digest(p) for p in sorted(folder.glob('*.py'))},
             data_sha=digest(folder/'manifest.json'),tokenizer=tokenizer_fingerprint()))


def graph(train,turns):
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
    return docs,TraceIndex({m:t['speaker']+' '+t['text'] for m,t in turns.items()},records)


def assemble(turns,direct,by_date,note,linked,tokenizer):
    # All arms preserve the first five turns. Keep note last, reserve the exact
    # token cost of the whole note, then fill the remaining identical budget.
    trailer='\nEarlier interaction (answer may be fallible):\n'+note if note else ''
    if trailer and count_tokens(trailer,tokenizer)>600:
        raise ValueError('Experience record longer than expected. No truncation.')
    selected=list(direct)
    def render_ids(ids):
        return '\n'.join(render(turns[m]) for m in ids)+trailer
    def fits(text):
        return len(text.encode())<=16000 and count_tokens(text,tokenizer)<=CAP
    assert fits(render_ids(selected))
    pool=list(dict.fromkeys([*linked,*by_date]))
    for m in pool:
        if len(selected)>=35:
            break
        if m not in selected and fits(render_ids(selected+[m])):
            selected.append(m)
    text=render_ids(selected)
    return selected,text,count_tokens(text,tokenizer)


def retrieve(folder,cache,ns):
    start=perf_counter()
    lock=read(folder/'lock.json')
    assert all(digest(folder/f)==h for f,h in lock['modules'].items())
    out=folder/ns
    out.mkdir(exist_ok=True)
    assert not (out/'refs.json').exists()
    train=read(folder/f'{ns}.train.json')
    test=read(folder/f'{ns}.test.json')
    turns=raw.get_turns(cache,ns)
    dense=np.load(cache/f'{ns}.similarity.npy',mmap_mode='r')[-len(test):]
    questions=np.load(cache/f'{ns}.npy',mmap_mode='r')[-300:]
    similarity=questions[len(train):]@questions[:len(train)].T
    replies=np.load(cache/f'{ns}.reply.npy',allow_pickle=False)[-len(test):]
    doc,index=graph(train,turns)
    assert list(doc)==read(cache/f'{ns}.reply.json')['ids']
    assert replies.shape==(len(test),len(doc))
    search=raw.RawIndex(turns)
    tokenizer=tokenizer_fingerprint()
    bank_time=perf_counter()-start
    jobs={}
    rows=[]
    for i,example in enumerate(test):
        t0=perf_counter()
        idx=example['test_idx']
        text=question(example['input_prompt'])
        direct,seeds,adj,base=search.score(text,dense[i])
        direct_scores=dict(direct)
        for m,w in adj.items():
            direct_scores[m]=max(w,direct_scores.get(m,0.))
        first=sorted(direct_scores,key=lambda m:(-direct_scores[m],m))[:5]
        dates=temporal.dates(text)
        raw_sim=dict(zip(turns,dense[i].tolist(),strict=True))
        same_day=[m for m,t in turns.items() if t['date'] in dates and m not in first]
        by_date=sorted(same_day,key=lambda m:(-raw_sim[m],m))[:30]
        qsim={str(r['id']):float(similarity[i,j]) for j,r in enumerate(train)}
        nsim={m:float(replies[i,j]) for j,m in enumerate(doc)}
        arms={}
        cached={}
        for arm in ARMS:
            result=dict(note=None,sources=[]) if arm=='temporal' else index.retrieve(
                qsim,nsim,seeds,mode=arm,protected=first,limit=4,relevance=raw_sim)
            proposed=[p[0] for p in result['sources']]
            note=doc.get(result['note'])
            signature=(note,tuple(proposed))
            if signature not in cached:
                cached[signature]=assemble(turns,first,by_date,note,proposed,tokenizer)
            selected,context,n=cached[signature]
            key=f'{idx}:'+sha256(context.encode()).hexdigest()
            req=dict(key=key,messages=prompt(context,example['input_prompt']))
            assert jobs.setdefault(key,req)==req
            arms[arm]=dict(key=key,tokens=n,selected=selected,trace=result)
        rows.append(dict(id=idx,dates=dates,seeds=seeds,first=first,by_date=by_date,arms=arms,
                         seconds=perf_counter()-t0))
        if len(rows)%10==0:
            print(now(),ns,len(rows),len(jobs),flush=True)
    for name,data in [('requests',list(jobs.values())),('pending',list(jobs.values())),('reused',{}),
                      ('retrieval',rows),('plan',lock)]:
        write(out/(name+'.json'),data)
    write(out/'sealed.json',dict(time=now(),seconds=perf_counter()-start,bank_seconds=bank_time,
        n=len(test),arms=len(ARMS),jobs=len(jobs),linked_pairs=len(index.pair_counts),notes=len(index.ids),
        hashes={k:digest(out/k) for k in ['plan.json','pending.json','requests.json','reused.json','retrieval.json']}))
    print(now(),ns,'sealed',len(rows),len(jobs),flush=True)


if __name__=='__main__':
    folder=Path(sys.argv[1]).resolve()
    cache=folder.parent/'contextual-usage-20261214'
    if sys.argv[2]=='register':
        register(folder,cache)
    elif sys.argv[2] in CORPORA:
        retrieve(folder,cache,sys.argv[2])
    else:
        raise ValueError('Unknown holdout')
