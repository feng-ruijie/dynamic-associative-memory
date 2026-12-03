"""One explicit budget sensitivity run using verified, cache-replayed retrieval."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from .budget import count_tokens,tokenizer_fingerprint
from .cli import write_json
from .evaluation import evidence_metrics,mean
from .fixed_reader import repair_upstream_sources
from .full_demo import answer_metrics
from .local_smoke import object_schema,text
from .model_cache import ModelCache
from .run_validation import load_completed_run


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--parent',default='runs/locomo30_amem_original')
    p.add_argument('--audit',required=True);p.add_argument('--output',required=True)
    p.add_argument('--data',default='data/locomo/conv-30/system.json')
    p.add_argument('--labels',default='data/locomo/conv-30/evaluation.json')
    p.add_argument('--protocol',default='data/locomo/conv-30/answer_protocol_2000.json')
    a=p.parse_args()
    manifest,labels,original_rows=load_completed_run(a.parent,a.labels)
    audit_dir=Path(a.audit);audit=json.loads((audit_dir/'audit.json').read_text(encoding='utf-8'))
    audit_summary=json.loads((audit_dir/'summary.json').read_text(encoding='utf-8'))
    if not audit_summary.get('original_contexts_reproduced'):raise ValueError('Unverified retrieval replay')
    if audit_summary.get('parent_results_sha256')!=sha256((Path(a.parent)/'results.jsonl').read_bytes()).hexdigest():raise ValueError('Audit parent mismatch')
    for field,path in [('data_sha256',a.data),('labels_sha256',a.labels)]:
        if audit_summary.get(field)!=sha256(Path(path).read_bytes()).hexdigest():raise ValueError('Audit input mismatch')
    traces={(r['namespace_id'],r['query_id']):r for r in audit}
    if len(traces)!=len(original_rows):raise ValueError('Incomplete retrieval audit')
    protocol=json.loads(Path(a.protocol).read_text(encoding='utf-8-sig'));limit=protocol['memory_token_budget']
    if protocol['model']!='qwen3.5:4b' or protocol['temperature']!=0 or protocol['think'] is not False:raise ValueError('Unsupported reader settings')
    system=json.loads(Path(a.data).read_text(encoding='utf-8'));raw={s['namespace_id']:s['raw_interactions'] for s in system['namespaces']}
    golds={(ns,q['query_id']):q for ns,qs in labels.items() for q in qs}
    cache=ModelCache(context_length=protocol['context_length']);fingerprint=tokenizer_fingerprint()
    if manifest['llm'][cache.client.model]!=cache.digests[cache.client.model]:raise ValueError('Generation model changed')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for original in original_rows:
        ns=original['namespace_id'];qid=original['query_id'];trace=traces[(ns,qid)];context=''
        for line in trace['full_retrieval_text'].splitlines():
            matched=[r['interaction_id'] for r in raw[ns] if r['content'] in line]
            block='[source '+','.join(matched)+'] '+line
            proposed=context+'\n'+block if context else block
            if count_tokens(proposed,fingerprint)<=limit:context=proposed
        context,ids,unmatched=repair_upstream_sources(context,raw[ns])
        if count_tokens(context,fingerprint)>limit:raise ValueError('Budget exceeded')
        schema=object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ids} if ids else text()}})
        response=cache.chat([dict(role='system',content=protocol['system_prompt']),dict(role='user',content=context+'\nQuestion: '+original['question'])],schema,'budget_reader',protocol['max_output_tokens'])
        value=json.loads(response['message']['content'])
        if not isinstance(value.get('answer'),str) or not isinstance(value.get('source_ids'),list) or not set(value['source_ids'])<=set(ids):raise ValueError('Invalid answer/citations')
        gold=golds[(ns,qid)]; retrieval=dict(source_ids=ids,budget_used=len(context.encode('utf-8')),selected_ids=ids)
        row=dict(namespace_id=ns,query_id=qid,question=original['question'],answer=value,context=context,source_ids=ids,
                 context_tokens=count_tokens(context,fingerprint),unmatched_source_lines=unmatched,
                 metrics={**evidence_metrics(retrieval,gold),**answer_metrics(value['answer'],gold.get('answers',[]))})
        rows.append(row)
        with (out/'results.jsonl').open('a',encoding='utf-8') as h:h.write(json.dumps(row,ensure_ascii=False)+'\n')
        print('A-MEM budget',limit,qid,value['answer'],flush=True)
    summary={key:mean(r['metrics'][key] for r in rows) for key in rows[0]['metrics']}
    write_json(out/'summary.json',summary);write_json(out/'model_calls.json',cache.log)
    result_manifest=deepcopy(manifest)
    result_manifest.update(budget_tokens=limit,reader_protocol=protocol,reader_context_length=protocol['context_length'],
        parent_run=str(Path(a.parent).resolve()),audit_sha256=sha256((audit_dir/'audit.json').read_bytes()).hexdigest(),
        scope='探索性预算敏感性分析；没有重新构建图或调整检索参数；不是独立新测试',
        local_requests=sum(not x['cached'] for x in cache.log),cache_hits=sum(x['cached'] for x in cache.log))
    write_json(out/'manifest.json',result_manifest);print(out)


if __name__=='__main__':main()
