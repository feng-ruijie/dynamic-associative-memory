"""Cache-only replay of author-code retrieval; never call an LLM on a miss."""
import argparse
import contextlib
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import time

from .budget import count_tokens,tokenizer_fingerprint
from .cli import write_json
from .fixed_reader import repair_upstream_sources
from .model_cache import ModelCache,canonical,ROOT
from .run_validation import load_completed_run


class CacheMiss(BaseException):
    pass


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',default='runs/locomo30_amem_original')
    p.add_argument('--data',default='data/locomo/conv-30/system.json')
    p.add_argument('--labels',default='data/locomo/conv-30/evaluation.json')
    p.add_argument('--output',required=True)
    a=p.parse_args()
    manifest,labels,rows=load_completed_run(a.run,a.labels)
    source=ROOT/'.local/baselines/amem/memory_layer.py'
    if sha256(source.read_bytes()).hexdigest()!=manifest['upstream_sha256']:
        raise ValueError('Upstream code differs from original run')
    if sha256(Path(a.data).read_bytes()).hexdigest()!=manifest['data_hash']:
        raise ValueError('Input data differs from original run')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    cache=ModelCache(context_length=manifest['llm_context_length'])
    if cache.digests!=manifest['llm']:raise ValueError('Model digests changed')
    cache_keys=[]
    def cached_request(kind,payload,call):
        key=sha256(canonical(payload).encode()).hexdigest();path=cache.root/(key+'.json')
        if not path.exists():raise CacheMiss(f'Aborted without model call: {key}')
        cache_keys.append(key)
        return json.loads(path.read_text(encoding='utf-8'))
    cache.request=cached_request
    spec=importlib.util.spec_from_file_location('audit_upstream',source)
    upstream=importlib.util.module_from_spec(spec);spec.loader.exec_module(upstream)
    class Controller:
        def get_completion(self,prompt,response_format,temperature=0.7):
            schema=response_format.get('json_schema',{}).get('schema')
            response=cache.chat([dict(role='system',content='You must respond with a JSON object.'),dict(role='user',content=prompt)],schema,'amem_original_core',1536)
            return response['message']['content']
    upstream.LLMController=lambda *args,**kwargs:SimpleNamespace(llm=Controller())
    encoder=upstream.SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu',local_files_only=True)
    upstream.SentenceTransformer=lambda *args,**kwargs:encoder
    system=json.loads(Path(a.data).read_text(encoding='utf-8'))
    original_rows={(r['namespace_id'],r['query_id']):r for r in rows}
    token_hash=tokenizer_fingerprint();audits=[];started=time.perf_counter()
    with (out/'replay.log').open('w',encoding='utf-8') as log:
        for scenario in system['namespaces']:
            ns=scenario['namespace_id'];raw=scenario['raw_interactions']
            with contextlib.redirect_stdout(log):
                agent=upstream.AgenticMemorySystem(llm_backend='ollama',llm_model=cache.client.model,refresh_index=manifest['refresh_index'])
            for i,r in enumerate(raw):
                content=r['content'] if r['content'].startswith('Speaker ') else 'Speaker '+r.get('speaker_id','user')+'says : '+r['content']
                with contextlib.redirect_stdout(log):agent.add_note(content,time=r.get('recorded_at') or 'unknown',id=r['interaction_id'])
                if (i+1)%50==0:print('cached replay',i+1,'/',len(raw),flush=True)
            expected=json.loads((Path(a.run)/(ns+'_notes.json')).read_text(encoding='utf-8'))
            fields=('id','content','context','keywords','tags','links','timestamp')
            actual=[vars(n) for n in agent.memories.values()]
            if [{k:n[k] for k in fields} for n in actual]!=[{k:n[k] for k in fields} for n in expected]:
                raise ValueError('Cache replay did not reproduce saved note contents')
            notes=list(agent.memories.values())
            for gold in labels[ns]:
                qid=gold['query_id'];question=gold['query'];k=manifest['retrieve_k']
                seed_ids=[notes[int(i)].id for i in agent.retriever.search(question,k)]
                expanded=agent.find_related_memories_raw(question,k)
                _,expanded_ids,_=repair_upstream_sources(expanded,raw)
                context=''
                for line in expanded.splitlines():
                    matched=[r['interaction_id'] for r in raw if r['content'] in line]
                    block='[source '+','.join(matched)+'] '+line
                    candidate=context+'\n'+block if context else block
                    if count_tokens(candidate,token_hash)<=manifest['budget_tokens']:context=candidate
                saved=original_rows[(ns,qid)]
                if context!=saved['context']:raise ValueError('Replayed packed context differs from saved original')
                _,packed_ids,_=repair_upstream_sources(context,raw)
                sets=[set(s) for s in gold.get('evidence_sets',[]) if s]
                def recall(ids):return max((len(set(ids)&s)/len(s) for s in sets),default=None)
                audits.append(dict(namespace_id=ns,query_id=qid,question=question,seed_ids=seed_ids,expanded_ids=expanded_ids,
                    packed_ids=packed_ids,seed_recall=recall(seed_ids),expanded_recall=recall(expanded_ids),packed_recall=recall(packed_ids),
                    expanded_tokens=count_tokens(expanded,token_hash),packed_tokens=count_tokens(context,token_hash),
                    full_retrieval_text=expanded,context_matches_original=True))
    def average(key):
        values=[r[key] for r in audits if r[key] is not None]
        return sum(values)/len(values) if values else None
    summary=dict(queries=len(audits),cache_reads=len(cache_keys),new_model_calls=0,
        seed_recall=average('seed_recall'),expanded_recall=average('expanded_recall'),packed_recall=average('packed_recall'),
        average_expanded_tokens=average('expanded_tokens'),average_packed_tokens=average('packed_tokens'),
        original_contexts_reproduced=True,upstream_failures=dict(upstream.FAILURES),elapsed_seconds=time.perf_counter()-started,
        parent_results_sha256=sha256((Path(a.run)/'results.jsonl').read_bytes()).hexdigest(),
        data_sha256=sha256(Path(a.data).read_bytes()).hexdigest(),labels_sha256=sha256(Path(a.labels).read_bytes()).hexdigest())
    write_json(out/'audit.json',audits);write_json(out/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
