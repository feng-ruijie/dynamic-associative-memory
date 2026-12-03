"""Restore author's actual query expansion and answer_question methods.

Memory construction is cache-replayed identically. Local backbone and cached
construction settings still differ from the paper; no claim of paper scores.
"""
import argparse
import ast
import contextlib
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random
import re
from types import SimpleNamespace
from typing import Optional

from .budget import count_tokens,tokenizer_fingerprint
from .cli import write_json
from .fixed_reader import repair_upstream_sources
from .full_demo import answer_metrics
from .model_cache import ModelCache,canonical,ROOT
from .run_validation import load_completed_run


class MissingCache(BaseException):pass


def refusal_like(answer):
    value=answer.strip().casefold()
    return value in {'unknown','不知道','not mentioned','not specified'} or value.startswith('no mention of ') or bool(re.search(r'not mentioned.*(?:context|conversation)',value))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--parent',default='runs/locomo30_amem_original')
    parser.add_argument('--data',default='data/locomo/conv-30/system.json')
    parser.add_argument('--labels',default='data/locomo/conv-30/evaluation.json')
    parser.add_argument('--output',required=True)
    a=parser.parse_args()
    manifest,labels,parent_rows=load_completed_run(a.parent,a.labels)
    system=json.loads(Path(a.data).read_text(encoding='utf-8'))
    if sha256(Path(a.data).read_bytes()).hexdigest()!=manifest['data_hash']:raise ValueError('Input changed')
    memory_source=ROOT/'.local/baselines/amem/memory_layer.py'
    evaluator_source=ROOT/'.local/baselines/amem/test_advanced.py'
    if sha256(memory_source.read_bytes()).hexdigest()!=manifest['upstream_sha256']:raise ValueError('Upstream memory code changed')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    builder_cache=ModelCache(context_length=manifest['llm_context_length'])
    if builder_cache.digests!=manifest['llm']:raise ValueError('Model changed')
    hits=[]
    def cached_only(kind,payload,call):
        key=sha256(canonical(payload).encode()).hexdigest();path=builder_cache.root/(key+'.json')
        if not path.exists():raise MissingCache('Aborting replay without model call: '+key)
        hits.append(key);return json.loads(path.read_text(encoding='utf-8'))
    builder_cache.request=cached_only
    spec=importlib.util.spec_from_file_location('native_upstream_memory',memory_source)
    upstream=importlib.util.module_from_spec(spec);spec.loader.exec_module(upstream)
    class BuilderController:
        def get_completion(self,prompt,response_format,temperature=0.7):
            return builder_cache.chat([dict(role='system',content='You must respond with a JSON object.'),dict(role='user',content=prompt)],
                response_format.get('json_schema',{}).get('schema'),'replay',1536)['message']['content']
    upstream.LLMController=lambda *args,**kwargs:SimpleNamespace(llm=BuilderController())
    encoder=upstream.SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu',local_files_only=True)
    upstream.SentenceTransformer=lambda *args,**kwargs:encoder
    tree=ast.parse(evaluator_source.read_text(encoding='utf-8'))
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='advancedMemAgent']
    if len(classes)!=1:raise ValueError('Author evaluator class not found')
    scope=dict(Optional=Optional,json=json,random=random,AgenticMemorySystem=upstream.AgenticMemorySystem,LLMController=upstream.LLMController)
    exec(compile(ast.Module(body=classes,type_ignores=[]),str(evaluator_source),'exec'),scope)
    NativeAgent=scope['advancedMemAgent']
    reader_cache=ModelCache(context_length=16384)
    tokenizer_hash=tokenizer_fingerprint();results=[];failures=[];responses=[]
    class NativeController:
        def get_completion(self,prompt,response_format,temperature=0.7):
            schema=response_format.get('json_schema',{}).get('schema')
            response=reader_cache.chat([dict(role='system',content='You must respond with a JSON object.'),dict(role='user',content=prompt)],
                schema,'native_author_evaluation',1024,temperature=temperature)
            responses.append(dict(prompt=prompt,schema=schema,temperature=temperature,response=response))
            return response['message']['content']
    with (out/'replay.log').open('w',encoding='utf-8') as log:
        for scenario in system['namespaces']:
            ns=scenario['namespace_id'];raw=scenario['raw_interactions']
            with contextlib.redirect_stdout(log):memory=upstream.AgenticMemorySystem(llm_backend='ollama',llm_model=builder_cache.client.model,refresh_index=False)
            for index,r in enumerate(raw):
                content=r['content'] if r['content'].startswith('Speaker ') else 'Speaker '+r.get('speaker_id','user')+'says : '+r['content']
                with contextlib.redirect_stdout(log):memory.add_note(content,time=r.get('recorded_at') or 'unknown',id=r['interaction_id'])
                if (index+1)%100==0:print('cache replay',index+1,flush=True)
            expected=json.loads((Path(a.parent)/(ns+'_notes.json')).read_text(encoding='utf-8'))
            fields=('id','content','context','keywords','tags','links','timestamp')
            if [{k:vars(n)[k] for k in fields} for n in memory.memories.values()]!=[{k:n[k] for k in fields} for n in expected]:raise ValueError('Replayed notes changed')
            native=NativeAgent.__new__(NativeAgent)
            native.memory_system=memory; native.retrieve_k=manifest['retrieve_k']; native.temperature_c5=0.5
            controller=SimpleNamespace(llm=NativeController());native.retriever_llm=controller;memory.llm_controller=controller
            captured={}
            def retrieve(content,k=10):
                captured['keywords']=content
                captured['context']=memory.find_related_memories_raw(content,k=k)
                return captured['context']
            native.retrieve_memory=retrieve
            for gold in labels[ns]:
                if gold['category'] not in (1,2,4):raise ValueError('Only preselected categories 1/2/4; never pass reference answers')
                captured.clear();start=len(responses)
                try:
                    with contextlib.redirect_stdout(log):response,prompt,context=native.answer_question(gold['query'],gold['category'],answer='')
                    prediction=json.loads(response)['answer']
                    if not isinstance(prediction,str):raise ValueError('Invalid native answer')
                    error=None
                except Exception as exc:
                    prediction='[ERROR]';context=captured.get('context','');prompt=None;error=f'{type(exc).__name__}: {exc}'
                    failures.append(dict(query_id=gold['query_id'],error=error))
                _,source_ids,_=repair_upstream_sources(context,raw)
                sets=[set(s) for s in gold.get('evidence_sets',[]) if s]
                row=dict(namespace_id=ns,query_id=gold['query_id'],question=gold['query'],category=gold['category'],
                    answer=dict(answer=prediction,source_ids=[]),citations_requested=False,context=context,source_ids=source_ids,
                    context_tokens=count_tokens(context,tokenizer_hash),keywords=captured.get('keywords'),prompt=prompt,error=error,
                    native_calls=responses[start:],metrics={**answer_metrics(prediction,gold['answers']),
                    'evidence_recall':max((len(set(source_ids)&s)/len(s) for s in sets),default=None),
                    'all_evidence_success':int(any(s<=set(source_ids) for s in sets)) if sets else None})
                results.append(row)
                with (out/'results.jsonl').open('a',encoding='utf-8') as h:h.write(json.dumps(row,ensure_ascii=False)+'\n')
                print(gold['query_id'],prediction,'context_tokens=',row['context_tokens'],flush=True)
    output_manifest=dict(manifest)
    output_manifest.update(evaluation_variant='upstream advancedMemAgent methods restored',budget_tokens=16384,
        memory_budget_policy='no added 512/2000 cutoff; entire original retrieved context; total request guarded by 16k window',
        reader_context_length=16384,reader_temperature=0.7,reader_output_cap=1024,think=False,
        evaluator_sha256=sha256(evaluator_source.read_bytes()).hexdigest(),construction_cache_reads=len(hits),
        local_reader_calls=sum(not r['cached'] for r in reader_cache.log),errors=failures,upstream_failures=dict(upstream.FAILURES),
        scope='恢复原作者查询扩展与分类提示的本地诊断；仍是Qwen3.5 4B量化、单对话30题、沿用先前greedy构建记忆，不是论文原分数复现',
        reference_answer_sent=False,category_labels_used=True)
    write_json(out/'manifest.json',output_manifest);write_json(out/'model_calls.json',reader_cache.log)
    write_json(out/'unknown_summary.json',dict(total=len(results),literal_unknown_count=sum(r['answer']['answer'].strip().lower() in ('unknown','不知道') for r in results),
        refusal_like_count=sum(refusal_like(r['answer']['answer']) for r in results),
        refusal_cases=[dict(query_id=r['query_id'],answer=r['answer']['answer']) for r in results if refusal_like(r['answer']['answer'])],errors=failures))
    print(out)


if __name__=='__main__':main()
