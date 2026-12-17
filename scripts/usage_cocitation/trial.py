"""Fit usage edges without seeing gold. Lock weights on dev, then retrieve test without scoring it."""
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import numpy as np

if __package__:
    from .pilot import BASE,N,check,digest,read,scenario,write
    from .split import SOURCE,norm
    from associative_memory.cocitation import CitationEvent,CitationHistory,rerank,usage_edges
else:
    from pilot import BASE,N,check,digest,read,scenario,write
    from split import SOURCE,norm
    from cocitation import CitationEvent,CitationHistory,rerank,usage_edges
from associative_memory import retrieval
from associative_memory.budget import count_tokens
from associative_memory.retrieval import Retriever,build_context
from associative_memory.usage_study import FrozenEdges,rewired


GAINS=(.12,.25,.5)
STEPS=(0,5,10,20,N)
ARMS=('bare','static','shown','rank_matched','cited','shuffled','related','pair_only','combined')
ANSWER_ARMS=('bare','static','shown','cited','related','pair_only','combined')
SEED=20261213


def now():
    return datetime.now().astimezone().isoformat()


def register(out):
    spec=dict(training='Simulated history. 36 distinct prompts per conversation, fixed source-bearing metadata graph '
              'with semantic edges hidden, no adaptive changes to the logging policy. No reference answers or gold evidence.',
              dev='Three gains only, selected by highest mean annotated source recall of combined on dev. '
                  'Ties: fewer regressions vs bare, then lower gain. No test tuning.',
              primary='Combined vs bare, macro recall on valid unmodified IDs at 2000 tokens. '
                      'Full coverage, per-dialogue effects, wins/ties/losses and official LoCoMo F1 are secondary.',
              attribution='Compare combined vs related for incremental pair utility. Also check raw co-selection, '
                          'count-matched rank pairs, unweighted-by-query citation reinforcement, shuffled edges, '
                          'conditioned pair-only and original content graph. Same retriever and budget.',
              phases='Fit once. Lock edge lists and gain before test. Frozen test predictions must precede test scoring. '
                     'History-length sweep is retrieval-only. Only the last step is used for final 4B answers.',
              gains=list(GAINS),steps=list(STEPS),arms=list(ARMS),answer_arms=list(ANSWER_ARMS),seed=SEED,
              code={k:digest(out/k) for k in ['trial.py','pilot.py','cocitation.py','split.py','usage_bf16_build.py']},
              source=read(out/'split.json')['dataset'],split=digest(out/'split.json'),
              blocked=read(out/'split.json')['hashes']['test.json'],training_plan=digest(out/'training-plan.json'))
    target=out/'protocol.json'
    if target.exists():
        assert read(target)==spec
    else:
        write(target,spec)
        write(out/'registered.json',dict(time=now(),protocol=digest(target)))
    return spec


def train_trace(out):
    trace=read(out/'training-plan.json')['training']
    dev=read(check(out,'dev.json'))
    held=read(check(out,'test.json'))
    splits=[[r for rows in d.values() for r in rows] for d in (trace,dev)]+[held]
    for identity in (lambda r:(r['ns'],r['index']),lambda r:norm(r['question'])):
        keys=[{identity(r) for r in group} for group in splits]
        assert all(len(k)==len(group) for k,group in zip(keys,splits))
        assert len(set.union(*keys))==sum(map(len,keys))
    assert [len(v) for v in splits]==[N*3,36,96]
    assert digest(out/'support-inputs.json')==read(out/'support-cost.json')['inputs']
    requests=read(out/'support-inputs.json')
    replies=[r for b in (out/'support-outputs.jsonl').read_text(encoding='utf8').splitlines()
             for r in json.loads(b)['rows']]
    assert len(replies)==len(requests)==N*3
    grouped={ns:[] for ns in trace}
    for q,r in zip(requests,replies,strict=True):
        ns=q['ns']
        assert [ns,q['index'],q['context_hash']]==r['key']
        assert q['question']==trace[ns][q['step']-1]['question']
        assert sha256(q['context'].encode()).hexdigest()==q['context_hash']
        assert r['messages'][-1]['content']==q['context']+'\nQuestion: '+q['question']
        grouped[ns].append(dict(shown=q['selected_ids'],cited=r['cited'],question=q['question'],
                                id=q['index'],step=q['step'],status=r['status']))
    return grouped


def fit(out):
    histories=train_trace(out)
    trained={}
    for ns,rows in histories.items():
        with scenario(out,ns,'support') as (db,enc,cfg):
            sid_map={n['source_ids'][0]:n['memory_id'] for n in db.list_nodes(ns)}
            events=tuple(CitationEvent(ns,str(x['id']),x['question'],tuple(x['shown']),
                                       tuple(sid_map[s] for s in x['cited'])) for x in rows)
            start=perf_counter()
            cited=usage_edges(events,cfg)
            elapsed=perf_counter()-start
            shown=usage_edges(events,cfg,'shown')
            matched=usage_edges(events,cfg,'rank_matched')
            shuffled,audit=rewired(cited,SEED,500)
            trained[ns]=dict(events=[asdict(e) for e in events],seconds=elapsed,rewiring=audit,
                edges=dict(cited=cited,rank_matched=matched,shown=shown,shuffled=shuffled),
                statuses=dict(Counter(x['status'] for x in rows)),
                citation_sizes=dict(Counter(len(e.cited) for e in events)),
                multi_source=sum(len(e.cited)>=2 for e in events))
    write(out/'history.json',trained)
    return trained


def pack(scores,notes,sources,cfg):
    selected=[]
    context=''
    ids=[]
    for mid in sorted(scores,key=lambda k:(-scores[k],k)):
        if len(selected)==cfg.max_selected_nodes:
            break
        nxt=selected+[notes[mid]]
        text,keys=build_context(nxt,sources,layout=cfg.evidence_layout)
        if len(text.encode())<=cfg.budget_bytes and count_tokens(text,cfg.tokenizer_sha256)<=cfg.budget_tokens:
            selected,context,ids=nxt,text,keys
    return dict(context=context,context_tokens=count_tokens(context,cfg.tokenizer_sha256),source_ids=ids,
                selected_ids=[n['memory_id'] for n in selected],context_hash=sha256(context.encode()).hexdigest())


def brief(r):
    return {k:r[k] for k in ('context','context_tokens','source_ids','selected_ids','context_hash')}


def evaluate(out,stage,trained,gain=None):
    dev=stage=='dev'
    if dev:
        groups=read(check(out,'dev.json'))
    else:
        groups={ns:[] for ns in trained}
        for q in read(check(out,'test.json')):
            groups[q['ns']].append(q)
    cases=[]
    for ns,queries in groups.items():
        with scenario(out,ns,stage) as (db,enc,cfg):
            # The query lookup for history requires only namespaced earlier questions.
            if not dev:
                with np.load(check(out,'candidate_queries.npz')) as z:
                    enc.memory.update(zip(z['texts'].tolist(),z['vectors'],strict=True))
            notes={n['memory_id']:n for n in db.list_nodes(ns)}
            raw={s['interaction_id']:s for s in db.list_raw(ns)}
            standard=Retriever(db,enc,cfg)
            events=tuple(CitationEvent(**evt) for evt in trained[ns]['events'])
            histories={n:CitationHistory(events[:n],enc,cfg.retention) for n in STEPS}
            for q in queries:
                query=q['question']
                # Features depend on the current question and frozen corpus only.
                # Reuse these scores across alternative graphs for the same question.
                cosine=standard._similarities(query,notes,False)
                hybrid=retrieval.hybrid_scores(query,notes,raw,enc,cosine)
                with patch.object(Retriever,'_similarities',return_value=cosine),patch.object(
                        retrieval,'hybrid_scores',return_value=hybrid):
                    bare=standard.retrieve('bare',query)
                    full=standard.retrieve(ns+'__compact_paired',query)
                    arms={'bare':brief(bare),'static':brief(full)}
                    if not dev:
                        with patch.object(db,'list_semantic_edges',return_value=[]):
                            for key,edges in trained[ns]['edges'].items():
                                view=FrozenEdges(db,'history',edges)
                                arms[key]=brief(Retriever(view,enc,cfg).retrieve('history',query))
                scores={r['memory_id']:r['score'] for r in bare['ranked']}
                assert pack(scores,notes,raw,cfg)==arms['bare']
                seeds={s:hybrid[s] for s in bare['seeds']}
                variants={}
                cache={}
                def apply(d,p,g):
                    values,promoted=rerank(bare['ranked'],hybrid,bare['selected_ids'],d,p,g)
                    key=tuple(sorted(promoted.items()))
                    if key not in cache:
                        cache[key]=pack(values,notes,raw,cfg) if promoted else arms['bare']
                    return dict(**cache[key],promoted=promoted)
                for n in ([N] if dev else STEPS):
                    direct,pairs,log=histories[n].activate(ns,query,seeds)
                    if dev:
                        for g in GAINS:
                            variants[str(g)]=apply(direct,pairs,g)
                    else:
                        variants[str(n)]=apply(direct,pairs,gain)
                        if n==N:
                            arms.update(related=apply(direct,{},gain),pair_only=apply({},pairs,gain),
                                        combined=variants[str(n)])
                            assert set(arms)==set(ARMS)
                        if n==0:
                            assert variants['0']['context']==arms['bare']['context']
                cases.append(dict(**q,arms=arms,variants=variants,activations=log,seeds=seeds,
                                  session_sources=sorted(raw)))
            print(stage,ns,len(queries),'retrieved',flush=True)
    return cases


def choose(out):
    started=perf_counter()
    protocol=register(out)
    assert digest(SOURCE)==protocol['source']
    trained=fit(out)
    cases=evaluate(out,'dev',trained)
    # Only the dedicated development questions are scored for model selection.
    samples={s['sample_id']:s['qa'] for s in read(SOURCE)}
    dev=[]
    for q in cases:
        item=samples[q['ns']][q['index']]
        assert item['question']==q['question']
        gold=set(item.get('evidence',[]))
        if not gold or not gold<=set(q['session_sources']):
            continue
        options=dict(bare=q['arms']['bare'],**q['variants'])
        dev.append(dict(ns=q['ns'],index=q['index'],gold=sorted(gold),
                   scores={k:len(gold.intersection(v['source_ids']))/len(gold) for k,v in options.items()}))
    grid={}
    for g in ('bare',*map(str,GAINS)):
        vals=[q['scores'][g] for q in dev]
        diff=[v-q['scores']['bare'] for v,q in zip(vals,dev)]
        grid[g]=dict(n=len(vals),recall=100*mean(vals),complete=sum(v==1 for v in vals),
                     better=sum(v>0 for v in diff),worse=sum(v<0 for v in diff))
    best=max(GAINS,key=lambda g:(grid[str(g)]['recall'],-grid[str(g)]['worse'],-g))
    write(out/'dev-results.json',dict(cases=cases,labels=dev))
    write(out/'lock.json',dict(time=now(),seconds=perf_counter()-started,grid=grid,gain=best,
          hashes={k:digest(out/k) for k in ('protocol.json','training-plan.json','history.json',
                                           'dev-results.json','support-outputs.jsonl','support-inputs.json')}))
    print('LOCKED',grid,best,flush=True)


def test(out):
    started=perf_counter()
    lock=read(out/'lock.json')
    assert all(digest(out/k)==v for k,v in lock['hashes'].items())
    register(out)
    cases=evaluate(out,'test',read(out/'history.json'),lock['gain'])
    write(out/'retrieval.json',cases)
    rows=[]
    for q in cases:
        for arm in ANSWER_ARMS:
            rows.append(dict(ns=q['ns'],index=q['index'],question=q['question'],arm=arm,**q['arms'][arm]))
    write(out/'test-inputs.json',rows)
    write(out/'sealed.json',dict(time=now(),seconds=perf_counter()-started,lock=digest(out/'lock.json'),
               retrieval=digest(out/'retrieval.json'),test_inputs=digest(out/'test-inputs.json')))
    print('Frozen contexts',len(rows),'unique inputs',len({(r['ns'],r['index'],r['context_hash']) for r in rows}))


if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    {'register':register,'dev':choose,'test':test}[sys.argv[2]](out)
