"""Strong raw-vector control: candidate/node caps cannot underfill the budget."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import shutil

from .budget import tokenizer_fingerprint
from .cli import write_json
from .config import Config
from .evaluation import evidence_metrics,mean
from .full_demo import answer_metrics
from .local_smoke import object_schema,text
from .model_cache import ModelCache,SemanticEncoder
from .retrieval import Retriever
from .run_validation import verify_unused_build
from .store import Store


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--built',default='runs/locomo30_full_local/built.sqlite')
    p.add_argument('--data',default='data/locomo/conv-30/system.json')
    p.add_argument('--labels',default='data/locomo/conv-30/evaluation.json')
    p.add_argument('--protocol',default='data/locomo/conv-30/answer_protocol_2000.json')
    p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=['raw','vector'],default='raw')
    a=p.parse_args()
    system=json.loads(Path(a.data).read_text(encoding='utf-8'))
    protocol=json.loads(Path(a.protocol).read_text(encoding='utf-8-sig'))
    if protocol['model']!='qwen3.5:4b' or protocol['temperature']!=0 or protocol['think'] is not False:raise ValueError('Unsupported reader')
    cache=ModelCache(context_length=protocol['context_length']);encoder=SemanticEncoder(cache)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);shutil.copy2(a.built,out/'memory.sqlite')
    rows=[];checks=[];pending=[];configs={}
    with Store(out/'memory.sqlite') as store:
        verify_unused_build(store,system)
        for s in system['namespaces']:
            ns=s['namespace_id'];n=len(s['raw_interactions'])
            if a.mode=='vector':n=len(store.list_nodes(ns))
            cfg=Config(direct_k=n,seed_k=1,max_selected_nodes=n,budget_bytes=1000000,
                budget_tokens=protocol['memory_token_budget'],tokenizer_sha256=tokenizer_fingerprint(),
                encoder_id=encoder.model_id,embedding_digest=cache.digests[encoder.model_id])
            configs[ns]=asdict(cfg);store.create_run(ns+'__'+a.mode+'_fill',ns,a.mode,cfg.to_dict())
        labels=json.loads(Path(a.labels).read_text(encoding='utf-8'))['namespaces']
        for ns,queries in labels.items():
            rid=ns+'__'+a.mode+'_fill';before=store.state_hash(ns,rid)
            retriever=Retriever(store,encoder,Config(**configs[ns]))
            for gold in queries:pending.append((ns,gold,retriever.retrieve(rid,gold['query'])))
            if before!=store.state_hash(ns,rid):raise RuntimeError('Retrieval mutated state')
            checks.append(dict(run_id=rid,check='frozen_state',passed=True))
        for ns,gold,retrieval in pending:
            ids=retrieval['source_ids']
            schema=object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ids} if ids else text()}})
            response=cache.chat([dict(role='system',content=protocol['system_prompt']),dict(role='user',content=retrieval['context']+'\nQuestion: '+gold['query'])],schema,'raw_fill_reader',protocol['max_output_tokens'])
            value=json.loads(response['message']['content'])
            if not isinstance(value.get('answer'),str) or not isinstance(value.get('source_ids'),list) or not set(value['source_ids'])<=set(ids):raise ValueError('Invalid answer/citations')
            row=dict(mode=a.mode+'_budget_fill',namespace_id=ns,query_id=gold['query_id'],question=gold['query'],answer=value,retrieval=retrieval,
                metrics={**evidence_metrics(retrieval,gold),**answer_metrics(value['answer'],gold.get('answers',[]))})
            rows.append(row)
            with (out/'results.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
            print(a.mode+' fill',gold['query_id'],value['answer'],flush=True)
    write_json(out/'summary.json',{a.mode+'_budget_fill':{k:mean(r['metrics'][k] for r in rows) for k in rows[0]['metrics']}})
    write_json(out/'checks.json',checks);write_json(out/'model_calls.json',cache.log)
    write_json(out/'manifest.json',dict(evaluation_kind='budget_fill_control',controlled_mode=a.mode,models=cache.digests,
        budget_tokens=protocol['memory_token_budget'],configurations=configs,reader_protocol=protocol,
        data_sha256=sha256(Path(a.data).read_bytes()).hexdigest(),labels_sha256=sha256(Path(a.labels).read_bytes()).hexdigest(),
        selection='all eligible records are cosine candidates; greedy whole-source filling under same budget, no query expansion or graph reranking',
        cloud_calls=0,scope='探索性强基线控制；不改变问题或参考答案',local_requests=sum(not r['cached'] for r in cache.log)))
    print(out)


if __name__=='__main__':main()
