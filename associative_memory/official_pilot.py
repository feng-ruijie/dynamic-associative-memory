"""Small paired on-device evaluation against the pinned upstream A-MEM agent."""
import argparse
import ast
from collections import Counter
import contextlib
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random
from statistics import mean
from typing import Optional

import numpy as np

from .budget import count_tokens, tokenizer_fingerprint
from .cli import write_json
from .config import Config
from .model_cache import ModelCache, SemanticEncoder, ROOT
from .reader import SHORT_READER, is_refusal
from .retrieval import Retriever
from .store import Store

UPSTREAM = ROOT/'.local/baselines/amem'
COMMIT = 'f9a173dec325d84fcc97e7828775c7b241c33466'
SOURCE = ROOT/'data/locomo/locomo10.json'
SYSTEM = ROOT/'data/locomo/conv-26/system.json'
PREVIOUS = ROOT/'data/locomo/conv-26/evaluation.json'
FROZEN_DB = ROOT/'runs/opt_conv26_paired/memory.sqlite'
NS = 'conv-26'
ARMS = ('author', 'ours', 'shared_reader')
HASHES = {
    'memory_layer.py':'dd8f871da00a57a2218de63ba9792336dd5bf040ec4502beaea22739bd865d3c',
    'test_advanced.py':'e6c7bc249f5f57aba4c62fe3b96dfa95fb77e1540008726f937fc1c136aedcee',
    'utils.py':'2f4303ff0775b67f2c328fa5df88af36172596b064ea2f661924730a355fcd3c',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fix_protocol(out):
    corpus = read(SOURCE)
    sample_index = next(i for i,s in enumerate(corpus) if s['sample_id']==NS)
    qa = corpus[sample_index]['qa']
    # Exclude both IDs and exact repeated question texts from earlier experiments.
    previous = read(PREVIOUS)['namespaces'][NS]
    used_ids = {r['query_id'] for r in previous}
    used_text = {r['query'].strip().casefold() for r in previous}
    rng = random.Random(20261119)
    chosen = []
    for category in range(1,6):
        eligible = [i for i,q in enumerate(qa) if q['category']==category and f'q{i:04}' not in used_ids
                    and q['question'].strip().casefold() not in used_text]
        chosen.extend(rng.sample(eligible, 8))
    spec = dict(namespace=NS,sample_index=sample_index,selection_seed=20261119,questions=sorted(chosen),
                previous_questions_excluded=sorted(used_ids),source_sha256=digest(SOURCE),system_sha256=digest(SYSTEM),
                implementation_commit=COMMIT,upstream_files=HASHES,generator='qwen3.5:4b',think=False,
                server_context=16384,author_retrieve_k=10,author_refresh_index=False,our_memory_budget=2000,
                answer_temperature=0.7,choice_temperature=0.5,arms=list(ARMS),
                author='Original advancedMemAgent init, add_memory, keyword generation, retrieval, category prompts and answer_question. Local HTTP transport and response cache.',
                ours='Previously frozen compact profile. Natural question for retrieval; own short reader for categories 1–4. Same forced choice and order for category 5.',
                shared_reader='Original A-MEM question expansion, MiniLM, answer prompt and sampling on both sides. Our note index/graph and context packing; same per-question context ceiling as full A-MEM retrieval.',
                primary='Mean per-question author token-set F1 on all 32 answerable questions, ours minus author. Require positive delta. Report all categories.',
                secondary='Corrected-reference F1 across all 40 and category-5 correct refusal without giving trap. Report legacy adversarial F1 separately.',
                interpretation='New questions from one previously used conversation. Scores describe this pilot; differences across unseen conversations remain uncertain.',
                frozen_files={n:digest(ROOT/'associative_memory'/n) for n in ('official_pilot.py','retrieval.py','reader.py','evidence.py','model_cache.py')})
    path=out/'protocol.json'
    if path.exists() and read(path)!=spec: raise ValueError('Protocol or code changed; use new output directory')
    if not path.exists():write_json(path,spec)
    return spec


def official_sources():
    for file,expected in HASHES.items():
        if digest(UPSTREAM/file)!=expected:raise ValueError('Unexpected upstream file: '+file)
    spec=importlib.util.spec_from_file_location('amem_official_pilot',UPSTREAM/'memory_layer.py')
    core=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    # Import the exact class definition without the module-level downloader or paid backend.
    path=UPSTREAM/'test_advanced.py'
    definitions=[n for n in ast.parse(path.read_text(encoding='utf8')).body
                 if isinstance(n,ast.ClassDef) and n.name=='advancedMemAgent']
    if len(definitions)!=1:raise ValueError('Missing author class')
    scope=dict(Optional=Optional,json=json,random=random,AgenticMemorySystem=core.AgenticMemorySystem,LLMController=core.LLMController)
    exec(compile(ast.Module(definitions,[]),str(path),'exec'),scope)
    return core,scope['advancedMemAgent']


class LocalTransport:
    """Adapter at LiteLLM transport only; every caller's messages, schema and temperature pass through."""
    def __init__(self, cache):
        self.cache=cache
        self.phase='author_build'
        self.calls=[]

    def __call__(self, model, messages, response_format, temperature, **options):
        from types import SimpleNamespace
        if model not in ('ollama/qwen3.5:4b','ollama_chat/qwen3.5:4b') or options.get('api_base','http://localhost:11434')!='http://localhost:11434':
            raise ValueError('Unexpected model or endpoint')
        schema=response_format['json_schema']['schema']
        response=self.cache.chat(messages,schema,self.phase,2048,temperature=temperature)
        self.calls.append(dict(key=self.cache.log[-1]['key'],temperature=temperature))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=response['message']['content']))])


class MiniLM:
    def __init__(self, model):
        self.model = model
        self.documents = {}
        self.model_id = 'sentence-transformers/all-MiniLM-L6-v2'

    def encode(self, text):
        return self.encode_many([text])[0]

    def encode_many(self, texts):
        new = list(dict.fromkeys(t for t in texts if t not in self.documents))
        if new:
            vecs=self.model.encode(new,normalize_embeddings=True,show_progress_bar=False)
            self.documents.update(zip(new,vecs))
        return np.array([self.documents[t] for t in texts])


def prepare_agent(raw, out, cache):
    core, cls = official_sources()
    transport=LocalTransport(cache)
    core.completion=transport
    cpu_model=core.SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu',local_files_only=True)
    core.SentenceTransformer=lambda *a, **kw: cpu_model
    agent=cls(cache.client.model,'ollama',10,0.5)
    # Author code chooses which notes to evolve and generates all metadata.
    # Do not silently continue if its fallback swallowed an inference failure.
    with (out/'upstream.log').open('w',encoding='utf8') as log:
        for i,r in enumerate(raw,1):
            with contextlib.redirect_stdout(log): agent.add_memory(r['content'],time=r['recorded_at'])
            if core.FAILURES.get('llm_call',0):raise RuntimeError('Upstream LLM request failed; inspect upstream.log')
            if i%20==0 or i==len(raw):
                print(f'A-MEM build {i}/{len(raw)}',flush=True);log.flush()
    write_json(out/'author_build.json',dict(records=len(raw),notes=len(agent.memory_system.memories),
        failures=dict(core.FAILURES),cache_keys=transport.calls.copy(),model_digest=cache.digests[cache.client.model]))
    return agent,cpu_model,transport


def evaluate(out, *, protocol=None, system=SYSTEM, snapshot=FROZEN_DB):
    from dataclasses import replace
    out.mkdir(parents=True,exist_ok=True)
    if (out/'inference.json').is_file() and read(out/'inference.json')['complete']:
        if protocol is None:
            from .official_pilot_report import audit

            audit(out)
        elif protocol!=read(out/'protocol.json'):
            raise ValueError('Completed output belongs to a different protocol')
        return
    spec=fix_protocol(out) if protocol is None else protocol
    namespace=spec['namespace']
    if digest(system)!=spec['system_sha256'] or digest(SOURCE)!=spec['source_sha256']:
        raise ValueError('Frozen evaluation inputs differ from protocol')
    if protocol is not None:
        execution=out/'execution_manifest.json'
        frozen={n:digest(Path(__file__).with_name(n)) for n in ('official_pilot.py','official_pilot_report.py')}
        manifest=dict(protocol_sha256=digest(out/'protocol.json'),snapshot_sha256=digest(snapshot), files=frozen)
        if execution.exists() and read(execution)!=manifest:
            raise ValueError('The replication evaluator or snapshot changed between attempts')
        if not execution.exists():
            write_json(execution,manifest)
    raw=read(system)['namespaces'][0]['raw_interactions']
    cache=ModelCache(context_length=spec['server_context'],max_calls=2000)
    if 'models' in spec and cache.digests!=spec['models']:
        raise ValueError('Local model versions differ from protocol')
    fp=tokenizer_fingerprint()
    # Build once, then precompute our embeddings before the author model loads.
    qs=read(SOURCE)[spec['sample_index']]['qa']
    rid=namespace+'__compact_paired'
    with Store(snapshot) as src:
        initial_state=src.state_hash(namespace,rid)
        if not (out/'memory.sqlite').exists():src.backup(out/'memory.sqlite')
    with Store(out/'memory.sqlite') as store:
        if store.list_raw(namespace)!=StoreRecords(raw,namespace):raise ValueError('Memory snapshot differs from common corpus')
        cfg=Config(**store.get_run(rid)['config'])
        if cfg.evidence_layout!='compact' or cfg.budget_tokens!=2000 or cfg.embedding_digest!=cache.digests['qwen3-embedding:0.6b']:
            raise ValueError('Unexpected demo configuration')
        if 'our_configuration' in spec and cfg.to_dict()!=spec['our_configuration']:
            raise ValueError('Our retrieval configuration differs from protocol')
        check=store.state_hash(namespace,rid)
        if check!=initial_state:
            raise ValueError('Evaluation memory differs from the built snapshot')
        retriever=Retriever(store,SemanticEncoder(cache),cfg)
        our_contexts={i:retriever.retrieve(rid,qs[i]['question']) for i in spec['questions']}
        if store.state_hash(namespace,rid)!=check:raise ValueError('Our memory changed')
        agent,mini,transport=prepare_agent(raw,out,cache)
        # Shared-reader arm uses our frozen notes with the author's MiniLM and
        # exact same expanded retrieval query. No author candidate is discarded.
        encoder=MiniLM(mini)
        original_retrieve=agent.retrieve_memory
        for i in spec['questions']:
            file=out/f'q{i:04}.json'
            if file.exists():continue
            q=qs[i];question=q['question'];cat=int(q['category'])
            trap=str(q['adversarial_answer']) if cat==5 else ''
            keys=[]; transport.calls.clear()
            def author_retrieve(words,k=10):
                keys.append(words)
                return original_retrieve(words,k=k)
            agent.retrieve_memory=author_retrieve
            transport.phase='author_qa'
            rng=random.Random(f"42:{spec['sample_index']}:{i}")
            with contextlib.redirect_stdout(None):
                response,prompt,context=agent.answer_question(question,cat,trap,rng)
            if len(transport.calls)!=2 or len(keys)!=1:raise RuntimeError('Incomplete upstream question')
            native_answer=json.loads(response)['answer']
            full_tokens=count_tokens(context,fp)
            final_key=transport.calls[-1]['key']
            # Replace only the context region, never substitutions elsewhere in the prompt.
            if not context or prompt.count(context)!=1:raise ValueError('Cannot isolate author context')
            author=dict(answer=native_answer,context=context,context_tokens=full_tokens,
                answer_key=final_key,query_key=transport.calls[0]['key'],expanded_query=keys[0],prompt=prompt)
            ctx=our_contexts[i]; temperature=0.5 if cat==5 else 0.7
            if cat==5:
                messages=[dict(role='system',content='You must respond with a JSON object.'),
                          dict(role='user',content=prompt.replace(context,ctx['context'],1))]
                schema={'type':'object','properties':{'answer':{'type':'string'}},'required':['answer'],'additionalProperties':False}
            else:
                from .local_smoke import object_schema,text
                messages=[dict(role='system',content=SHORT_READER),dict(role='user',content=ctx['context']+'\nQuestion: '+question)]
                schema=object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ctx['source_ids']}}})
            response=cache.chat(messages,schema,'our_qa',2048,temperature=temperature)
            value=json.loads(response['message']['content'])
            if not isinstance(value['answer'],str) or not set(value.get('source_ids',[]))<=set(ctx['source_ids']):raise ValueError('Invalid own response')
            ours=dict(answer=value['answer'],actual_citations=value.get('source_ids'),context=ctx['context'],
                      context_tokens=ctx['context_tokens'],answer_key=cache.log[-1]['key'])
            cap=max(1,full_tokens)
            mrid=namespace+'__minilm_cap_'+str(cap)
            cc=replace(cfg,encoder_id=encoder.model_id,embedding_digest='',budget_tokens=cap,budget_bytes=100000)
            store.create_run(mrid,namespace,'static',cc.to_dict())
            matched=Retriever(store,encoder,cc).retrieve(mrid,keys[0] or question)
            short_prompt=prompt.replace(context,matched['context'],1)
            transport.phase='shared_reader_qa'
            result=agent.memory_system.llm_controller.llm.get_completion(short_prompt,
                response_format={'type':'json_schema','json_schema':{'name':'response','strict':True,'schema':{
                'type':'object','properties':{'answer':{'type':'string'}},'required':['answer'],'additionalProperties':False}}},temperature=temperature)
            if len(transport.calls)!=3:raise RuntimeError('Shared-reader request failed')
            shared=dict(answer=json.loads(result)['answer'],context=matched['context'],
                context_tokens=matched['context_tokens'],budget=cap,answer_key=transport.calls[-1]['key'],prompt=short_prompt)
            pending=file.with_suffix('.tmp')
            write_json(pending,dict(question_index=i,question=question,category=cat,
                                   author=author,ours=ours,shared_reader=shared))
            pending.replace(file)
            print(f'completed q{i:04} ({cat})',flush=True)
        if store.state_hash(namespace,rid)!=check:raise RuntimeError('Frozen state changed during evaluation')
    write_json(out/'inference.json',dict(model=cache.client.model,digests=cache.digests,
        context_length=spec['server_context'],think=False,calls=cache.log,cloud_calls=0,namespace=namespace,
        complete=all((out/f'q{i:04}.json').is_file() for i in spec['questions'])))


def StoreRecords(raw,namespace=NS):
    with Store(':memory:') as tmp:
        for record in raw:tmp.add_raw(record)
        return tmp.list_raw(namespace)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    evaluate(args.output)
