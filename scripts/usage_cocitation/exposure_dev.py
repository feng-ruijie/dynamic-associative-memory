"""Exploratory follow-up. Only 108 histories and 36 development queries are allowed."""
from dataclasses import replace
from pathlib import Path
from random import Random
from time import perf_counter
from unittest.mock import patch
import sys

from associative_memory import retrieval
from associative_memory.usage_study import FrozenEdges
from associative_memory.retrieval import Retriever
from trial import SEED, CitationEvent, check, digest, now, pack, read, rerank, scenario, write, brief
from exposure import ExposureHistory


def run(base):
    start=perf_counter()
    out=base/'dev-exposure'
    lock=read(base/'lock.json')
    assert all(digest(base/k)==v for k,v in lock['hashes'].items())
    data=read(base/'history.json')
    dev=read(check(base,'dev.json'))
    assert sum(map(len,dev.values()))==36
    spec=dict(time=now(),gain=lock['gain'],seed=SEED,stage='Exploratory development only',
              split=digest(base/'dev.json'),lock=digest(base/'lock.json'),
              methods=['bare','shown','raw','excess','permuted'],
              code={k:digest(out/k) for k in ('exposure.py','exposure_dev.py')},
              rule='Fixed gain inherited from the first study, at most two new records. '
                   'Permute only historical question texts within each dialogue. '
                   'Reuse prior exposure sets. No new queries to any generative or embedding model.')
    write(out/'plan.json',spec)
    rows=[]
    for ns,group in dev.items():
        events=[CitationEvent(**e) for e in data[ns]['events']]
        assert len(events)==36 and all(str(q['index'])!=e.event_id for q in group for e in events)
        texts=[e.query for e in events]
        Random(SEED).shuffle(texts)
        permuted=[replace(e,query=t) for e,t in zip(events,texts,strict=True)]
        with scenario(base,ns,'dev') as (db,enc,cfg):
            notes={n['memory_id']:n for n in db.list_nodes(ns)}
            sources={s['interaction_id']:s for s in db.list_raw(ns)}
            history=ExposureHistory(events,enc,cfg.retention)
            control=ExposureHistory(permuted,enc,cfg.retention)
            retr=Retriever(db,enc,cfg)
            for q in group:
                question=q['question']
                cosine=retr._similarities(question,notes,False)
                scores=retrieval.hybrid_scores(question,notes,sources,enc,cosine)
                with patch.object(Retriever,'_similarities',return_value=cosine),patch.object(
                        retrieval,'hybrid_scores',return_value=scores),patch.object(db,'list_semantic_edges',return_value=[]):
                    bare=retr.retrieve('bare',question)
                    view=FrozenEdges(db,'history',data[ns]['edges']['shown'])
                    shown=Retriever(view,enc,cfg).retrieve('history',question)
                seeds={s:scores[s] for s in bare['seeds']}
                excess,raw=history.activate(ns,question,seeds)
                shuffled,_=control.activate(ns,question,seeds)
                variants=dict(bare=brief(bare),shown=brief(shown))
                cache={}
                for name,boost in [('raw',raw),('excess',excess),('permuted',shuffled)]:
                    updated,promoted=rerank(bare['ranked'],scores,bare['selected_ids'],{},boost,spec['gain'])
                    key=tuple(sorted(promoted.items()))
                    if key not in cache:
                        cache[key]=pack(updated,notes,sources,cfg) if promoted else brief(bare)
                    variants[name]=dict(**cache[key],promoted=promoted)
                rows.append(dict(**q,seeds=seeds,arms=variants))
            print(ns,len(group),flush=True)
    write(out/'contexts.json',rows)
    write(out/'done.json',dict(finished=now(),seconds=perf_counter()-start,api_calls=0,
          input_tokens=0,output_tokens=0,build_calls=0,queries=len(rows),contexts=digest(out/'contexts.json'),
          plan=digest(out/'plan.json')))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
