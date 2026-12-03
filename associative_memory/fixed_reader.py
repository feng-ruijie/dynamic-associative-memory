"""Re-answer every frozen public-test context using one preregistered reader.

No retrieval is re-run and no test answer is supplied to the model. The extra
pass standardizes language/context settings across author-code and local runs.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from .budget import count_tokens,tokenizer_fingerprint
from .cli import write_json
from .evaluation import evidence_metrics,mean
from .full_demo import answer_metrics
from .local_smoke import object_schema,text
from .model_cache import ModelCache
from .run_validation import load_completed_run


def repair_upstream_sources(context,raw_records):
    """Disambiguate identical/substrings by complete timestamp+content prefix."""
    lines=[];source_ids=[];unmatched=0
    for line in context.splitlines():
        body=line.split('] ',1)[1] if line.startswith('[source ') and '] ' in line else line
        matches=[r['interaction_id'] for r in raw_records if body.startswith(
            'talk start time:'+str(r.get('recorded_at') or 'unknown')+'memory content: '+r['content']+'memory context: ')]
        if len(matches)>1:
            raise ValueError('Ambiguous upstream source timestamp/content')
        if not matches: unmatched+=1
        lines.append('[source '+','.join(matches)+'] '+body)
        source_ids.extend(matches)
    return '\n'.join(lines),list(dict.fromkeys(source_ids)),unmatched


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True);p.add_argument('--output',required=True)
    p.add_argument('--data',default='data/locomo/conv-30/system.json')
    p.add_argument('--labels',default='data/locomo/conv-30/evaluation.json')
    p.add_argument('--protocol',default='data/locomo/conv-30/answer_protocol.json')
    a=p.parse_args(argv)
    manifest,labels,rows=load_completed_run(a.run,a.labels)
    system=json.loads(Path(a.data).read_text(encoding='utf-8'))
    if manifest.get('data_sha256',manifest.get('data_hash'))!=sha256(Path(a.data).read_bytes()).hexdigest():
        raise ValueError('System input differs from the completed run')
    protocol=json.loads(Path(a.protocol).read_text(encoding='utf-8-sig'))
    budget=protocol['memory_token_budget']
    actual_budget=manifest.get('budget_tokens',manifest.get('config',{}).get('budget_tokens'))
    if budget!=actual_budget:raise ValueError('Reader protocol would change the memory budget')
    if protocol['model']!='qwen3.5:4b' or protocol['temperature']!=0 or protocol['think'] is not False:
        raise ValueError('Unsupported local reader protocol')
    cache=ModelCache(context_length=protocol['context_length'])
    declared_models=manifest.get('models',manifest.get('llm',{}))
    if declared_models.get(cache.client.model)!=cache.digests[cache.client.model]:raise ValueError('Generation model weights changed')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    raw_by_ns={s['namespace_id']:s['raw_interactions'] for s in system['namespaces']}
    gold_by_key={(ns,q['query_id']):q for ns,qs in labels.items() for q in qs}
    result_rows=[];repairs=[];fingerprint=tokenizer_fingerprint()
    for original in rows:
        row=deepcopy(original); ns=row['namespace_id'];qid=row['query_id']
        retrieved=row.get('retrieval',row)
        if 'upstream_commit' in manifest:
            context,ids,unmatched=repair_upstream_sources(row['context'],raw_by_ns[ns])
            repairs.append(dict(namespace_id=ns,query_id=qid,old_source_ids=row['source_ids'],new_source_ids=ids,unmatched_lines=unmatched))
            row.update(context=context,source_ids=ids,context_tokens=count_tokens(context,fingerprint))
            retrieved=row
        context=retrieved['context'];ids=retrieved['source_ids']
        if count_tokens(context,fingerprint)>budget:raise ValueError('Repaired context exceeds budget')
        schema=object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ids} if ids else text()}})
        response=cache.chat([dict(role='system',content=protocol['system_prompt']),dict(role='user',content=context+'\nQuestion: '+row['question'])],
                            schema,'fixed_reader',protocol['max_output_tokens'])
        answer=json.loads(response['message']['content'])
        if not isinstance(answer.get('answer'),str) or not isinstance(answer.get('source_ids'),list) or not set(answer['source_ids'])<=set(ids):
            raise ValueError('Reader returned invalid answer/citation IDs')
        gold=gold_by_key[(ns,qid)]
        result=dict(context=context,source_ids=ids,budget_used=len(context.encode('utf-8')),selected_ids=retrieved.get('selected_ids',ids))
        row['answer']=answer
        row['metrics']={**evidence_metrics(result,gold),**answer_metrics(answer['answer'],gold.get('answers',[]))}
        row['generation_usage']={k:response.get(k) for k in ('prompt_eval_count','eval_count','total_duration')}
        result_rows.append(row)
        with (out/'results.jsonl').open('a',encoding='utf-8') as h:h.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(row.get('mode','amem'),qid,answer['answer'],flush=True)
    modes={r.get('mode','amem_original_core') for r in result_rows}
    summary={m:{k:mean(r['metrics'][k] for r in result_rows if r.get('mode','amem_original_core')==m)
                for k in result_rows[0]['metrics']} for m in sorted(modes)}
    write_json(out/'summary.json',summary);write_json(out/'model_calls.json',cache.log);write_json(out/'source_repairs.json',repairs)
    manifest.update(parent_run=str(Path(a.run).resolve()),parent_results_sha256=sha256((Path(a.run)/'results.jsonl').read_bytes()).hexdigest(),
                    reader_protocol=protocol,reader_protocol_sha256=sha256(Path(a.protocol).read_bytes()).hexdigest(),
                    reader_model_digest=cache.digests[cache.client.model],reader_context_length=protocol['context_length'],
                    local_requests=sum(not c['cached'] for c in cache.log),cache_hits=sum(c['cached'] for c in cache.log),
                    note='All contexts re-answered; upstream source IDs repaired by exact timestamp/content; retrieval selection not tuned.')
    write_json(out/'manifest.json',manifest)
    print(out)


if __name__=='__main__':main()
