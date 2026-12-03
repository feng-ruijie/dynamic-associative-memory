"""Paired 2x2 experiment. Retrieve and answer first; join gold evidence only for scoring."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .budget import count_tokens
from .config import Config
from .evaluation import evidence_metrics
from .evidence import compact_config
from .local_model import LOCAL_MODEL
from .model_cache import ModelCache, SemanticEncoder, ROOT
from .reader import SHORT_READER, is_refusal, read_evidence
from .retrieval import Retriever
from .store import Store
from .cli import write_json

MODES = {'before':('legacy','old'), 'reader_only':('legacy','new'),
         'memory_only':('compact','old'), 'after':('compact','new')}

# Negative controls have no reference in the source corpus and are scored
# separately from the public QA. Every prompt asks for a specific missing detail.
CONTROLS = [
    'What is the exact ISBN of the book that was discussed?',
    'What is the serial number of the camera used to take the photos?',
    'What is the full postal code of the home where the first speaker lives?',
    'What is the exact invoice number for the furniture purchase?',
    'What is the license plate number of the car used on the trip?',
    'What is the complete email address of the person who arranged the meeting?',
]


def config_for(old, layout):
    return old if layout == 'legacy' else compact_config(old)


def read_json(path):
    return Path(path).read_text(encoding='utf-8-sig')


def run(db, ns, labels_path, out, protocol_path):
    out.mkdir(parents=True, exist_ok=False)
    protocol=json.loads(read_json(protocol_path))
    labels=json.loads(read_json(labels_path))['namespaces'][ns]
    questions=[(g['query_id'], g['query']) for g in labels]
    questions += [(f'control-{i}', q) for i,q in enumerate(CONTROLS,1)]
    if len(set(k for k,_ in questions)) != len(questions): raise ValueError('Duplicate question')
    cache=ModelCache(); encoder=SemanticEncoder(cache)
    if not db.is_file(): raise FileNotFoundError(db)
    # Operate on an isolated copy, including when an existing demo has learned usage edges.
    with Store(db) as source:
        source.backup(out/'memory.sqlite')
    pending={}
    with Store(out/'memory.sqlite') as store:
        base=store.get_run(ns+'__static')
        cfg=Config(**base['config'])
        if (cfg.budget_tokens!=protocol['memory_token_budget'] or cfg.embedding_digest!=cache.digests[encoder.model_id]
                or protocol['model']!=LOCAL_MODEL): raise ValueError('Mismatched budget or model')
        for layout in ('legacy','compact'):
            rid=ns+'__'+layout+'_paired'
            chosen=config_for(cfg,layout)
            store.create_run(rid,ns,'static',chosen.to_dict())
            before=store.state_hash(ns,rid)
            retriever=Retriever(store,encoder,chosen)
            for qid,q in questions:
                result=retriever.retrieve(rid,q)
                store.record_event(rid,dict(result,event_id=qid,phase='query'))
                if count_tokens(result['context'],cfg.tokenizer_sha256)>cfg.budget_tokens:
                    raise RuntimeError('Memory budget exceeded')
                pending[(layout,qid)]=result
            if before!=store.state_hash(ns,rid):raise RuntimeError('Frozen memory changed')
    rows=[]
    for mode,(layout,reader) in MODES.items():
        for qid,q in questions:
            result=pending[(layout,qid)]
            value,response=read_evidence(cache,result,q,protocol['system_prompt'] if reader=='old' else SHORT_READER)
            row=dict(mode=mode,namespace_id=ns,query_id=qid,question=q,answer=value,retrieval=result,
                     refusal=is_refusal(value['answer']),literal_unknown=value['answer'].strip().casefold() in ('unknown','不知道'),
                     answer_tokens=response['eval_count'],prompt_tokens=response['prompt_eval_count'])
            rows.append(row)
        print(ns,mode,len(questions),'answers',flush=True)
    # No reference answers, evidence labels or categories go to model calls.
    lookup={g['query_id']:g for g in labels}
    with (out/'results.jsonl').open('x',encoding='utf-8') as results, (out/'controls.jsonl').open('x',encoding='utf-8') as controls:
        for row in rows:
            if row['query_id'] in lookup:
                row['metrics']=evidence_metrics(row['retrieval'],lookup[row['query_id']])
                target=results
            else:
                target=controls
            target.write(json.dumps(row,ensure_ascii=False)+'\n')
    write_json(out/'model_calls.json',cache.log)
    write_json(out/'manifest.json',dict(evaluation_kind='memory_reader_paired', config=cfg.to_dict(),
               compact_config=config_for(cfg,'compact').to_dict(),models=cache.digests,cloud_calls=0,
               dataset_description=ns,labels_sha256=sha256(labels_path.read_bytes()).hexdigest(),
               old_reader=protocol['system_prompt'],new_reader=SHORT_READER,method_map=MODES,
               local_requests=sum(not r['cached'] for r in cache.log),cache_hits=sum(r['cached'] for r in cache.log),
               code_sha256={f:sha256((Path(__file__).parent/f).read_bytes()).hexdigest() for f in
                             ['evidence.py','reader.py','retrieval.py','optimize_eval.py']},negative_controls=CONTROLS))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--db',type=Path,required=True)
    parser.add_argument('--namespace',required=True)
    parser.add_argument('--labels',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,default=ROOT/'data/locomo/conv-30/answer_protocol_2000.json')
    a=parser.parse_args();run(a.db,a.namespace,a.labels,a.output,a.protocol)
