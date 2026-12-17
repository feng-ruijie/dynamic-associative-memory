"""Run flat LightMem with author prompts and first replies from the DeepSeek API."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
import os
import sys
import time
from ds_core import RUN,DATA,Client,read,write,now,output,assigned,snapshot,canonical,sha256,digest


def build(api,ns,mem,native):
    from lightmem.memory.utils import clean_response
    from lightmem.memory.prompts import UPDATE_PROMPT
    start=time.perf_counter()
    dest=RUN/'lightmem'/ns
    plan=read(RUN/'lightmem'/(ns+'-plan.json'))
    assert plan['turns']==api.plan['cohort'][ns]['turns']
    jobs=[m for part in plan['groups'] for m in part['messages']]
    def generate(phase,idx,messages):
        return api.call('lightmem',ns,phase,str(idx),messages,.1,16000,schema={},top_p=.1)
    def extract(i):
        return generate('extract',i,jobs[i])
    with ThreadPoolExecutor(max_workers=10) as pool:
        raw=list(pool.map(extract,range(len(jobs))))
    cur=0
    empty=[]
    errors=[]
    for group in plan['groups']:
        conv=group['conversion']
        conv['topic_id_map']={int(k):v for k,v in conv['topic_id_map'].items()}
        conv['logger']=mem.logger
        parsed=[]
        for messages in group['messages']:
            txt=output(raw[cur])
            assert raw[cur]['request']['messages']==messages
            try:
                facts=clean_response(txt)
                for fact in facts:
                    fact['entry_type']='factual'
            except Exception as e:
                facts=[]
                errors.append([cur,type(e).__name__])
            if not facts:
                empty.append(cur)
            parsed.append(dict(input_prompt=messages,output_prompt=txt,cleaned_result=facts,entry_type='factual'))
            cur+=1
        entries=native.convert_extraction_results_to_memory_entries(extracted_results=parsed,**conv)
        mem.offline_update(entries)
    assert cur==plan['requests']
    snapshot('lightmem',ns,stage='indexed',turns=plan['turns'],extract_requests=cur,empty=empty,errors=errors)
    mem.construct_update_queue_all_entries()
    before=mem.embedding_retriever.get_all()
    write(dest/'pre.json',{str(e['id']):e['payload'] for e in before})
    return update_index(api,ns,mem,before,plan,cur,empty,errors,time.perf_counter()-start)


def update_index(api,ns,mem,before,plan,cur,empty,errors,prior_seconds):
    from lightmem.memory.prompts import UPDATE_PROMPT
    dest=RUN/'lightmem'/ns
    start=time.perf_counter()
    # Observe exactly which updates should be sent. The original update code uses
    # this frozen list of entries, then processes all decisions independently.
    manager=mem.manager
    prompts={}
    def capture(messages,**kw):
        prompts[canonical(messages)]=messages
        return '{"action":"ignore"}',{}
    manager.generate_response=capture
    for e in before:
        candidates=[x for x in before if any(p['id']==e['id'] and p['score']>=.9
                        for p in x['payload'].get('update_queue',[]))]
        if candidates:
            manager._call_update_llm(UPDATE_PROMPT,e,candidates)
    def update(k):
        return api.call('lightmem',ns,'update',sha256(k.encode()).hexdigest(),prompts[k],.1,16000,schema={},top_p=.1)
    keys=sorted(prompts)
    with ThreadPoolExecutor(max_workers=10) as pool:
        ready=dict(zip(keys,pool.map(update,keys),strict=True))
    seen=[]
    def replay(messages,**kw):
        key=canonical(messages)
        row=ready[key]
        seen.append(key)
        return output(row),row['response']['usage']
    manager.generate_response=replay
    mem.offline_update_all_entries(score_threshold=.9)
    assert set(seen)==set(keys)
    entries=mem.embedding_retriever.get_all()
    write(dest/'post.json',{str(e['id']):e['payload'] for e in entries})
    write(dest/'build.json',dict(turns=plan['turns'],segments=cur,empty=empty,errors=errors,
             update_requests=len(seen),unique_updates=len(ready),pre=len(before),post=len(entries),
             seconds_excluding_segment_and_load=prior_seconds+time.perf_counter()-start,plan_sha256=digest(RUN/'lightmem'/(ns+'-plan.json'))))
    snapshot('lightmem',ns,stage='post_update',pre=len(before),post=len(entries),updates=len(seen))
    return entries


def run(api):
    from locomo4_light import setup
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained('.local/scnet_models/Qwen3.5-4B',local_files_only=True)
    native,add,create=setup(RUN,tok)
    sys.modules.setdefault('spacy',ModuleType('spacy'))
    import search_locomo as search
    samples=search.parse_locomo_dataset(DATA)
    folder=Path('index-'+str(time.time_ns()))
    folder.mkdir()
    for ns in assigned('lightmem'):
        dest=RUN/'lightmem'/ns
        if (dest/'answers.json').exists():
            continue
        start=time.perf_counter()
        while not (RUN/'lightmem'/(ns+'-plan.json')).exists():
            if (RUN/'logs/segment.exit').exists():
                raise RuntimeError('Missing plan after segmentation')
            time.sleep(3)
        spec=api.plan['cohort'][ns]
        sample=samples[spec['profile']]
        assert sample['sample_id']==ns
        if not (dest/'retrieval.json').exists():
            if (dest/'pre.json').is_file():
                previous=read(dest/'status.json')
                assert previous['stage']=='indexed' and not (dest/'post.json').exists()
                original,=list(Path('.').glob('index-*/'+ns+'.json'))
                memory=create(ns,original.parent)
                before=memory.embedding_retriever.get_all()
                assert {str(e['id']):e['payload'] for e in before}==read(dest/'pre.json')
                plan=read(RUN/'lightmem'/(ns+'-plan.json'))
                began=min(p.stat().st_mtime-read(p)['seconds'] for p in (RUN/'receipts/lightmem'/ns/'extract').glob('*.json'))
                prior_seconds=(dest/'pre.json').stat().st_mtime-began
                print('RESUME_VERIFIED',ns,original,len(before),digest(dest/'pre.json'),flush=True)
                entries=update_index(api,ns,memory,before,plan,previous['extract_requests'],
                                     previous['empty'],previous['errors'],prior_seconds)
            else:
                memory=create(ns,folder)
                entries=build(api,ns,memory,native)
            retriever=search.VectorRetriever(memory.text_embedder)
            cases=[]
            for idx in spec['indices']:
                q=sample['qa'][idx]
                evidence=search.retrieve_combined(entries,retriever,q['question'],60)
                if len(evidence)!=60:
                    raise RuntimeError('Expected 60 hits')
                prompt=search.build_prompt_with_speaker_memories(q['question'],evidence)
                cases.append(dict(ns=ns,index=idx,category=q['category'],question=q['question'],
                             messages=[dict(role='system',content=prompt)],evidence=evidence))
            memory.embedding_retriever.client.close()
            write(dest/'retrieval.json',cases)
        cases=read(dest/'retrieval.json')
        def answer(row):
            r=api.call('lightmem',ns,'answer',str(row['index']),row['messages'],0.,4096)
            return dict(row,prediction=output(r))
        with ThreadPoolExecutor(max_workers=10) as pool:
            rows=list(pool.map(answer,cases))
        assert len(rows)==32
        write(dest/'answers.json',rows)
        snapshot('lightmem',ns,stage='complete',elapsed=time.perf_counter()-start,n=len(rows))


if __name__=='__main__':
    run(Client())
