"""Run the author's pinned A-MEM core with a local-only LLM transport.

This is a model/budget-adapted reproduction, not the original paper scores.
The upstream file is imported unchanged; substitutions are logged explicitly.
"""
import argparse
import contextlib
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from .budget import count_tokens, tokenizer_fingerprint
from .cli import write_json
from .evaluation import mean
from .full_demo import answer, answer_metrics
from .model_cache import ModelCache, ROOT

UPSTREAM_COMMIT='f9a173dec325d84fcc97e7828775c7b241c33466'


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',default=str(ROOT/'data/demo/system.json'))
    parser.add_argument('--labels',default=str(ROOT/'data/demo/evaluation.json'))
    parser.add_argument('--output',required=True)
    parser.add_argument('--budget',type=int,default=512)
    parser.add_argument('--retrieve-k',type=int,default=10)
    args=parser.parse_args(argv)
    out=Path(args.output); out.mkdir(parents=True,exist_ok=False)
    cache=ModelCache(context_length=8192); tokenizer_hash=tokenizer_fingerprint()
    upstream=ROOT/'.local/baselines/amem/memory_layer.py'
    spec=importlib.util.spec_from_file_location('upstream_amem',upstream)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)

    class Controller:
        def get_completion(self,prompt,response_format,temperature=0.7):
            schema=response_format.get('json_schema',{}).get('schema')
            # Explicitly guard the local 8k construction window; never silently truncate.
            if count_tokens(prompt,tokenizer_hash)>6400:
                raise ValueError('Upstream prompt exceeds local input reserve')
            response=cache.chat([dict(role='system',content='You must respond with a JSON object.'),
                                 dict(role='user',content=prompt)],schema,'amem_original_core',1536)
            return response['message']['content']

    # Only replace the API transport; original note/link/evolution code remains.
    module.LLMController=lambda *a,**kw:SimpleNamespace(llm=Controller())
    original_encoder=module.SentenceTransformer
    shared_encoder=original_encoder('sentence-transformers/all-MiniLM-L6-v2',device='cpu')
    module.SentenceTransformer=lambda *a,**kw:shared_encoder
    system=json.loads(Path(args.data).read_text(encoding='utf-8'))
    agents={}
    with (out/'upstream.log').open('w',encoding='utf-8') as log:
        for scenario in system['namespaces']:
            ns=scenario['namespace_id']
            with contextlib.redirect_stdout(log):
                agent=module.AgenticMemorySystem(llm_backend='ollama',llm_model=cache.client.model,refresh_index=False)
            for index,raw in enumerate(scenario['raw_interactions']):
                with contextlib.redirect_stdout(log):
                    content=raw['content'] if raw['content'].startswith('Speaker ') else 'Speaker '+raw.get('speaker_id','user')+'says : '+raw['content']
                    agent.add_note(content,time=raw.get('recorded_at') or 'unknown',id=raw['interaction_id'])
                log.flush()
                print(f'A-MEM {ns}: {index+1}/{len(scenario["raw_interactions"])}',flush=True)
            agents[ns]=agent
            write_json(out/(ns+'_notes.json'),[vars(n) for n in agent.memories.values()])
    labels=json.loads(Path(args.labels).read_text(encoding='utf-8'))['namespaces']
    results=[]
    for scenario in system['namespaces']:
        ns=scenario['namespace_id']; agent=agents[ns]
        for gold in labels[ns]:
            original=agent.find_related_memories_raw(gold['query'],k=args.retrieve_k)
            context=''; source_ids=[]
            # Whole upstream memory lines retained; only add citation IDs and
            # enforce the same context-token budget as our local comparison.
            for line in original.splitlines():
                matched=[r['interaction_id'] for r in scenario['raw_interactions'] if r['content'] in line]
                block='[source '+','.join(matched)+'] '+line
                candidate=context+'\n'+block if context else block
                if count_tokens(candidate,tokenizer_hash)<=args.budget:
                    context=candidate; source_ids.extend(matched)
            source_ids=list(dict.fromkeys(source_ids))
            retrieved=dict(context=context,source_ids=source_ids,budget_used=len(context.encode()),selected_ids=source_ids)
            response,usage=answer(cache,retrieved,gold['query'])
            sets=[set(s) for s in gold.get('evidence_sets',[]) if s]; have=set(source_ids)
            metrics=dict(evidence_recall=max((len(s&have)/len(s) for s in sets),default=None),
                         all_evidence_success=int(any(s<=have for s in sets)) if sets else None,
                         **answer_metrics(response['answer'],gold.get('answers',[])))
            row=dict(namespace_id=ns,query_id=gold['query_id'],question=gold['query'],answer=response,metrics=metrics,
                     context=context,context_tokens=count_tokens(context,tokenizer_hash),source_ids=source_ids)
            results.append(row)
            with (out/'results.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n')
            print('A-MEM answer',ns,gold['query_id'],response['answer'],flush=True)
    summary={k:mean(r['metrics'][k] for r in results) for k in results[0]['metrics']}
    write_json(out/'summary.json',summary)
    write_json(out/'model_calls.json',cache.log)
    write_json(out/'manifest.json',dict(upstream_commit=UPSTREAM_COMMIT,upstream_sha256=sha256(upstream.read_bytes()).hexdigest(),
        upstream_url=f'https://github.com/WujiangXu/A-mem/blob/{UPSTREAM_COMMIT}/memory_layer.py',
        llm=cache.digests,llm_context_length=8192,embedding='sentence-transformers/all-MiniLM-L6-v2 CPU',budget_tokens=args.budget,
        retrieve_k=args.retrieve_k,refresh_index=False,upstream_failures=dict(module.FAILURES),
        modifications=['LLM transport replaced by local Qwen3.5 4B, greedy nonthinking JSON Schema',
                       'original MiniLM encoder pinned to CPU; reuse singleton',
                       'same answer prompt as our demo; no query keyword expansion or category-specific prompts',
                       'add source IDs and pack complete original retrieval lines under token budget'],
        scope='原作者核心代码的小模型适配复现；不是原论文完整评测或分数',
        data_hash=sha256(Path(args.data).read_bytes()).hexdigest(),labels_hash=sha256(Path(args.labels).read_bytes()).hexdigest()))
    print(json.dumps(summary,ensure_ascii=False,indent=2));print(out)


if __name__=='__main__':main()
