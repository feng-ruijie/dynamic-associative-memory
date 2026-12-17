"""Evaluate the deployed interface with immutable model outputs, including matched controls."""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import sys,tempfile
import numpy as np

from associative_memory import directive_ledger as dl
from associative_memory.v1.engine import AgentMemory
from associative_memory.v1 import request,intent,ranking
from .common import RUN,SRC,CORE,read,sha,save,receipt,now,verify_reader,files
from . import embedding
from .measures import records,grade,summarize,paired

CONTROL = ranking.POLICIES
DIAGNOSTICS = ('typed_intent','typed_scope','typed_both','lexical_offline')


def assignments(stage):
    out=RUN/(stage+'-front')
    answers,cost=verify_reader(out)
    assert sha(RUN/stage/'prefixes.json')==read(out/'setup.json')['protocol']['source']
    index={(r['key'],r['id'],r['method']):r['job'] for r in read(out/'evidence.json')}
    assert len(index)==len(answers)
    return {k:answers[j] for k,j in index.items()},cost


def read_history(case,predictions,*,trusted=False):
    history=[]
    log=[]
    for row in case['events']:
        if row['kind']!='scope':
            history.append(row)
            continue
        model=predictions[case['id'],row['id'],'edit']
        code=model['output'].strip() if model['finish']=='eos' else None
        operation=dl.edit_code(code)
        actual={k:row.get(k,v) for k,v in (('op',None),('scope','none'),('days',0))}
        inferred=asdict(operation)
        # A mention and a one-off both leave the active default unchanged.
        target=dict(actual)
        if target['op']=='once':
            target['op']='ignore'
        log.append(dict(id=row['id'],prediction=inferred,expected=target,
                        right=inferred==target,invalid=operation.op=='invalid'))
        history.append(row if trusted else {**row,**inferred})
    return history,log


def parse_request(c,q,predictions,*,known=None):
    data={k:v for k,v in q.items() if k!='id'}
    if known is None:
        raw=predictions[c['id'],q['id'],'intent']
        parsed=intent.parse_model(raw['output'],format='json',finished=raw['finish']=='eos')
        data['intent']=request.recognize(request.Request(**data),lambda _:parsed)
    else:
        data['intent']=intent.Intent(known,'reference')
    return data


def selection_view(agent,q):
    snapshot=agent.snapshot(q['project'],before=q['time'])
    return snapshot


def evaluate(stage):
    t=perf_counter()
    base=RUN/stage
    if stage=='independent':
        from .freeze import verify
        verify()
    cases,truth=records(stage)
    front,cost=assignments(stage)
    encoder=embedding.load(stage)
    outputs=[]
    timings=[]
    builds=[]
    edits=[]
    counts=Counter()
    all_methods=(*CONTROL,*DIAGNOSTICS)
    with tempfile.TemporaryDirectory() as path:
        root=Path(path)/'journal.db'
        for case,labels in zip(cases,truth,strict=True):
            owner=case['id']
            assert owner==labels['id']
            refs={q['id']:q for q in labels['questions']}
            history,decisions=read_history(case,front)
            edits.append(dict(id=owner,decisions=decisions))
            counts.update(edit_total=len(decisions),edit_ok=sum(r['right'] for r in decisions),
                          edit_invalid=sum(r['invalid'] for r in decisions))
            before=perf_counter()
            with AgentMemory(root,owner,similarity=encoder) as agent:
                assert agent.record_batch(history)==len(history)
            builds.append(perf_counter()-before)
            with AgentMemory(root,owner,similarity=encoder) as agent,AgentMemory(root,owner+'-typed',similarity=encoder) as known:
                assert known.record_batch(case['events'])==len(case['events'])
                watermark=agent.journal.db.total_changes
                for q in case['queries']:
                    ref=refs[q['id']]
                    parsed=parse_request(case,q,front)
                    trusted=parse_request(case,q,front,known=ref['intent'])
                    counts['intent_total']+=1
                    counts['intent_ok']+=int(parsed['intent'].action==ref['intent'])
                    counts['intent_invalid']+=int(parsed['intent'].reason in ('unfinished','invalid'))
                    params,issue=request.overrides(q['text'])
                    counts['parameter_ok']+=int(not issue and params.get('workers')==ref['workers'])
                    start=perf_counter()
                    proposal=agent.suggest(parsed)
                    timings.append((perf_counter()-start)*1000.)
                    alternatives=agent.compare(parsed,policies=CONTROL)
                    assert alternatives['v1']==proposal
                    alternatives['typed_intent']=agent.suggest(trusted)
                    alternatives['typed_scope']=known.suggest(parsed)
                    alternatives['typed_both']=known.suggest(trusted)
                    with AgentMemory(root,owner) as offline:
                        alternatives['lexical_offline']=offline.suggest({k:v for k,v in q.items() if k!='id'})
                    measures={}
                    for name,value in alternatives.items():
                        invalid=value.intent.reason in ('unfinished','invalid') or value.reason=='invalid'
                        measures[name]=grade(value,ref,invalid=invalid)
                    outputs.append(dict(id=q['id'],case=owner,language=case['lang'],cluster=labels['cluster'],
                        kind=ref['kind'],world=labels['world'],days=ref['days'],intent=ref['intent'],
                        scores=measures,main=proposal.to_dict(),alternatives={k:dict(plan=v.plan,reason=v.reason,
                        picks=v.materials,top=list(v.ranking)[:3]) for k,v in alternatives.items() if k!='v1'}))
                assert agent.journal.db.total_changes==watermark
    folder=base/'native'
    save(folder/'edits.json',edits)
    save(folder/'details.json',outputs)
    panels=summarize(outputs,all_methods)
    effect={k:dict(accuracy=paired(outputs,'v1',k),cost=paired(outputs,'v1',k,'cost')) for k in all_methods if k!='v1'}
    timing=dict(sql_build_seconds=sum(builds),build_profiles=len(builds),timing_queries=len(timings),
                median_p95_ms=np.percentile(timings,[50,95]).tolist(),note='Stored CPU prefix, cached text vectors, '
                'already parsed intent, reopening a real SQLite database. No generation seconds included.')
    summary=dict(done=now(),seconds=perf_counter()-t,timing=timing,front_end=counts,read_cost=cost,
            embeddings=read(base/'vector.done.json'),panels=panels,effect=effect,methods=all_methods,
            data=sha(base/'dataset.json'),outputs=sha(folder/'details.json'),actions=sha(folder/'edits.json'),
            source=files([Path(__file__),SRC/'measures.py',*CORE.glob('*.py')]),
            note='First-output intent and scope in all main methods. Invalid intent or a blocking invalid '
                 'edit scores as failure; a valid uncertainty decision is compared to the gold action. '
                 'Typed labels enter three diagnostic controls only. Lexical offline uses no model for the '
                 'current request but retains the already recorded default effects.')
    receipt(folder/'summary.json',summary)
    print(stage,dict(counts),timing)
    print([(k,panels['all']['methods'][k]['correct']) for k in all_methods])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('calibration','independent')
    evaluate(sys.argv[1])
