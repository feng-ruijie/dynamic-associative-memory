"""Pinned LightMem LoCoMo ingestion and vector search on independent project diaries.

Only LLM transport is batched. Native extraction parsing, source matching, indexing
and offline update decisions are applied to the original first answers.
"""
from collections import Counter,defaultdict,deque
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace, ModuleType
from threading import Lock
import hashlib,json,subprocess,sys,os,time

from lm_probe import paths
from batch import digest,fingerprint,store,load,now,generate,load_model


def setup(root,cfg,base,source,tok):
    import light_transport as transport
    assert digest(Path(transport.__file__))==cfg['bridge']
    assert transport.REVISION==cfg['rev']
    native,_,_=transport.setup(source,SimpleNamespace(tokenizer=tok),12,16000,False)
    os.chdir(root)
    sys.path.insert(0,str(source/'experiments/locomo'))
    sys.modules.setdefault('spacy',ModuleType('spacy'))
    import add_locomo as add
    import search_locomo as search
    from lightmem.factory.memory_manager.openai import OpenaiManager
    from lightmem.memory.prompts import UPDATE_PROMPT
    add.LLMLINGUA_MODEL_PATH=str(base/'.local/scnet_models/llmlingua-2-bert-base-multilingual-cased-meetingbank')
    add.EMBEDDING_MODEL_PATH=str(base/'.local/scnet_models/all-MiniLM-L6-v2')
    add.LLM_MODEL=cfg['config']['model']
    # Reuse the author's configuration builder. No cloud client is instantiated.
    add.LightMemory=SimpleNamespace(from_config=lambda c:c)
    def create(ns,path):
        path.mkdir(exist_ok=True,parents=True)
        conf=add.load_lightmem(ns,'offline',SimpleNamespace(extraction_mode='flat'),str(path))
        conf['text_embedder']['configs']['model_kwargs']=dict(device='cpu',local_files_only=True)
        conf['memory_manager']=dict(model_name='transformers',configs=dict(
                model=str(base/'.local/scnet_models'/add.LLM_MODEL),max_tokens=16000,do_sample=False))
        conf['logging']=dict(level='WARNING',file_enabled=False)
        if not (root/'configuration.json').exists():
            store(root/'configuration.json',conf)
        mem=native.LightMemory.from_config(conf)
        mem.manager._call_update_llm=OpenaiManager._call_update_llm.__get__(mem.manager)
        return mem
    return native,add,search,create,UPDATE_PROMPT


def plan(case,api,work):
    native,add,_,create,_=api
    ns='p'+case['id']
    begin=perf_counter()
    native.GLOBAL_TOPIC_IDX=0
    mem=create(ns,work/'planning')
    groups=[]
    captured=[]
    extract=mem.manager.meta_text_extract
    convert=native.convert_extraction_results_to_memory_entries
    def capture_extract(**kwargs):
        captured.append(kwargs)
        return extract(**kwargs)
    def capture_converter(extracted_results,**kw):
        kw.pop('logger',None)
        kw['valid_source_ids']=[sorted(x) for x in kw['valid_source_ids']]
        req=[r['input_prompt'] for r in extracted_results]
        assert len(req)==len(kw['valid_source_ids']) and all(req)
        groups.append(dict(messages=req,convert=kw,kwargs=captured.pop(0)))
        return []
    mem.manager.collect=set()
    mem.manager.meta_text_extract=capture_extract
    native.convert_extraction_results_to_memory_entries=capture_converter
    try:
        for i,event in enumerate(case['history']):
            pair=[dict(role=role,content=event['content'] if role=='user' else '',
                   speaker_id='speaker_a',speaker_name='Operator',time_stamp=event['stamp'])
                  for role in ('user','assistant')]
            last=i==len(case['history'])-1
            mem.add_memory(messages=pair,METADATA_GENERATE_PROMPT=add.METADATA_GENERATE_PROMPT_locomo,
                           force_segment=last,force_extract=last)
        unique={tuple(r['content'] for r in prompt) for g in groups for prompt in g['messages']}
        assert unique==mem.manager.collect and not captured
    finally:
        native.convert_extraction_results_to_memory_entries=convert
        mem.embedding_retriever.client.close()
    return dict(id=case['id'],groups=groups,turns=len(case['history']),seconds=perf_counter()-begin)


def reply_table(jobs,rows):
    table=defaultdict(deque)
    lock=Lock()
    for j in jobs:
        obj=rows[j['key']]
        assert fingerprint(j['messages'])==obj['hash']
        table[obj['hash']].append(obj)
    def reply(messages,**kw):
        k=fingerprint(messages)
        with lock:
            if not table[k]:
                raise ValueError('Changed or extra upstream prompt')
            obj=table[k].popleft()
        n,m=obj['input_tokens'],obj['output_tokens']
        return obj['output'],dict(prompt_tokens=n,completion_tokens=m,total_tokens=n+m)
    return reply,table


def capture_updates(mem,entries,prompt,identifier):
    native=mem.manager.generate_response
    requests=[]
    try:
        for i,entry in enumerate(entries):
            companions=[r for r in entries if any(z['id']==entry['id'] and z['score']>=.9
                                 for z in r['payload'].get('update_queue',[]))]
            if not companions:
                continue
            def request(messages,**options):
                requests.append(dict(key=identifier+'-u-'+str(i),entry=str(entry['id']),messages=messages))
                return '{"action":"ignore"}',{}
            mem.manager.generate_response=request
            mem.manager._call_update_llm(prompt,entry,companions)
    finally:
        mem.manager.generate_response=native
    return requests


def index(case,plan_rows,jobs,replies,work,api):
    native,_,_,create,update_prompt=api
    start=perf_counter()
    ns='p'+case['id']
    mem=create(ns,work/'index')
    stats=[]
    for i,group in enumerate(plan_rows['groups']):
        part=[j for j in jobs if j['group']==i]
        replay,table=reply_table(part,replies)
        mem.manager.generate_response=replay
        # The original method handles malformed output. No recovery is applied.
        completed=mem.manager.meta_text_extract(**group['kwargs'])
        assert not any(table.values()) and len(completed)==len(part)
        fields=group['convert']
        kw={**fields,'topic_id_map':{int(k):v for k,v in fields['topic_id_map'].items()},
            'valid_source_ids':[set(v) for v in fields['valid_source_ids']],'logger':mem.logger}
        converted=native.convert_extraction_results_to_memory_entries(extracted_results=completed,**kw)
        mem.offline_update(converted)
        stats.append(dict(n=len(part),empty=sum(not (r or {}).get('cleaned_result') for r in completed),
            converted=len(converted),replies=completed))
    mem.construct_update_queue_all_entries()
    entries=mem.embedding_retriever.get_all()
    pre=[dict(id=str(x['id']),payload=x['payload']) for x in entries]
    updates=capture_updates(mem,entries,update_prompt,case['id'])
    return mem,updates,dict(groups=stats,seconds=perf_counter()-start,entries=pre)


def finish(case,mem,jobs,replies,api):
    _,_,search,_,_=api
    t=perf_counter()
    replay,table=reply_table(jobs,replies)
    mem.manager.generate_response=replay
    mem.offline_update_all_entries(score_threshold=.9)
    assert not any(table.values()),'Unconsumed update requests'
    entries=mem.embedding_retriever.get_all()
    post=[dict(id=str(x['id']),payload=x['payload']) for x in entries]
    built=perf_counter()-t
    retriever=search.VectorRetriever(mem.text_embedder)
    queries=[]
    for q in case['questions']:
        start=perf_counter()
        found=search.retrieve_combined(entries,retriever,q['text'],60)
        queries.append(dict(id=q['id'],seconds=perf_counter()-start,found=found))
    mem.embedding_retriever.client.close()
    return dict(id=case['id'],update_seconds=built,entries=post,queries=queries)


def run(root):
    start=perf_counter()
    cfg=load(root/'light.lock.json')
    assert not list(root.glob('*answers*')) and not list(root.glob('*labels*'))
    assert all(digest(root/f)==h for f,h in cfg['scripts'].items())
    assert digest(root/'diaries.json')==cfg['input']
    base,source=paths()
    assert subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()==cfg['rev']
    for name,hashed in cfg['official'].items():
        assert hashlib.sha256((source/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==hashed,name
    cases=load(root/'diaries.json')
    assert len(cases)==cfg['n']
    print(now(),'LOADING',len(cases),flush=True)
    tok,model,environment=load_model(base/'.local/scnet_models'/cfg['config']['model'])
    api=setup(root,cfg,base,source,tok)
    if not (root/'environment.json').exists():
        environment.update(compressor=digest(base/'.local/scnet_models/llmlingua-2/model.safetensors'),
            embedding=digest(base/'.local/scnet_models/all-MiniLM-L6-v2/model.safetensors'))
        store(root/'environment.json',environment)
    results=[]
    # Isolate each collection. Batching spans namespaces only for transport.
    for slot in range(0,len(cases),20):
        work=root/f'part-{slot:03d}'
        work.mkdir(exist_ok=True)
        if (work/'complete.json').exists():
            results.append(load(work/'complete.json'))
            continue
        part=cases[slot:slot+20]
        alljobs=[]
        for c in part:
            path=work/(c['id']+'.plan.json')
            if not path.exists():
                store(path,plan(c,api,work))
            data=load(path)
            for i,g in enumerate(data['groups']):
                for j,msg in enumerate(g['messages']):
                    alljobs.append(dict(key=c['id']+f'-e-{i}-{j}',project=c['id'],group=i,messages=msg))
            print(now(),work.name,'PLAN',c['id'],len(alljobs),flush=True)
        extracted=generate(model,tok,alljobs,work,'extract',batch=12)
        pending={}
        calls=[]
        for c in part:
            path=work/(c['id']+'.pre.json')
            local_jobs=[job for job in alljobs if job['project']==c['id']]
            if not path.exists():
                if (work/'index'/('p'+c['id'])).exists():
                    raise RuntimeError('Unsealed partial index: isolate before rebuilding')
                mem,updates,stats=index(c,load(work/(c['id']+'.plan.json')),local_jobs,extracted,work,api)
                store(path,dict(updates=updates,**stats))
            else:
                mem=api[3]('p'+c['id'],work/'index')
                updates=load(path)['updates']
            pending[c['id']]=(mem,updates)
            calls.extend(updates)
            print(now(),work.name,'INDEX',c['id'],len(updates),flush=True)
        replies=generate(model,tok,calls,work,'update',batch=16)
        summaries=[]
        for c in part:
            path=work/(c['id']+'.post.json')
            mem,jobs=pending[c['id']]
            if not path.exists():
                store(path,finish(c,mem,jobs,replies,api))
            else:
                mem.embedding_retriever.client.close()
            post=load(path)
            pre=load(work/(c['id']+'.pre.json'))
            summaries.append(dict(id=c['id'],pre=len(pre['entries']),post=len(post['entries']),
                    n=len(post['queries']),retrieved=[len(q['found']) for q in post['queries']],
                    empty=sum(g['empty'] for g in pre['groups']),updates=len(jobs)))
            print(now(),work.name,'POST',summaries[-1],flush=True)
        entry=dict(name=work.name,projects=summaries,extract=load(work/'extract.receipt.json'),
                   update=load(work/'update.receipt.json'))
        store(work/'complete.json',entry)
        results.append(entry)
    store(root/'finished.json',dict(parts=results,lock=digest(root/'light.lock.json'),
             seconds=perf_counter()-start,done=now(),gpu_calls=sum(i[p]['calls'] for i in results for p in ('extract','update'))))
    print(now(),'FINISHED',len(cases),flush=True)


if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]).resolve())
