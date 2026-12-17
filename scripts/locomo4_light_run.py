"""Materialize author LightMem LoCoMo plans, then query the post-update collections."""
from collections import Counter
from pathlib import Path
import json
import os
import sys
import time
from types import ModuleType

from locomo4 import (DATA, LLM, Generate, author, digest, load, now, read_json, stamp)
from locomo4_light import WRITER, setup, transport


def prepare_outputs(gen, ns, rows, mode):
    folder='lightmem/'+ns+'-'+mode
    ready={}
    batch=10 if mode=='extract' else 14
    for pos in range(0,len(rows),batch):
        items=rows[pos:pos+batch]
        prompts=[p for p,allowed in items]
        def check(text,i):
            if mode=='extract':
                transport.checked_facts(text)
                value=json.loads(text.removeprefix('```json').removeprefix('```').removesuffix('```').strip())
                for fact in (value['data'] if isinstance(value,dict) else value):
                    if fact['source_id'] not in items[i][1]:
                        raise ValueError('Unknown source ID')
            else:
                action=json.loads(text)
                if not isinstance(action,dict) or action.get('action') not in ('ignore','update','delete'):
                    raise ValueError('Invalid update')
                if action['action']=='update' and (not isinstance(action.get('new_memory'),str)
                                                   or not action['new_memory'].strip()):
                    raise ValueError('Missing revised memory')
        if mode=='extract':
            schema=dict(type='object',required=['data'],properties=dict(data=dict(type='array',
                items=dict(type='object',required=['fact','source_id'],properties=dict(
                fact=dict(type='string'),source_id=dict(type='integer'))))))
        else:
            schema=dict(type='object',required=['action'],properties=dict(
                action=dict(type='string',enum=['ignore','update','delete']),new_memory=dict(type='string')))
        tag=f'{pos:04}'
        try:
            replies=gen.batch(folder,tag,prompts,schema=schema,limit=WRITER,validate=check)
        except RuntimeError as e:
            if not str(e).startswith('Invalid outputs:') or mode!='extract':
                raise
            retries=read_json(gen.out/folder/(tag+'.retry'))['attempts']
            replies=[None]*len(items)
            for b in retries:
                for r in b['rows']:
                    if 'error' not in r:
                        replies[r['index']]=r['text']
            for i,v in enumerate(replies):
                if v is not None:
                    continue
                schema['properties']['data']['items']['properties']['source_id']['enum']=items[i][1]
                replies[i]=gen.batch(folder,tag+f'-source-{i}',[prompts[i]],schema=schema,limit=WRITER,
                                    strict=True,validate=lambda text,_:check(text,i))[0]
        for i,(prompt,text) in enumerate(zip(prompts,replies,strict=True)):
            check(text,i)
            key=tuple(m['content'] for m in prompt)
            n=len(gen.tok.apply_chat_template(prompt,tokenize=True,add_generation_prompt=True,
                      enable_thinking=False,return_dict=True)['input_ids'])
            m=len(gen.tok.encode(text,add_special_tokens=False))
            ready[key]=text,dict(prompt_tokens=n,completion_tokens=m,total_tokens=n+m)
    return ready


def update(gen,ns,memory):
    from lightmem.memory.prompts import UPDATE_PROMPT
    memory.construct_update_queue_all_entries()
    all_entries=memory.embedding_retriever.get_all()
    before={str(x['id']):x['payload'] for x in all_entries}
    if any('update_queue' not in p for p in before.values()):
        raise ValueError('Queue construction was incomplete')
    stamp(Path(ns+'-pre.json'),before)
    manager=memory.manager
    prompts={}
    original=manager.generate_response
    def capture(messages,**options):
        prompts[str(entry['id'])]=messages
        return '{"action":"ignore"}',{}
    manager.generate_response=capture
    for entry in all_entries:
        sources=[x for x in all_entries if any(c['id']==entry['id'] and c['score']>=.9
                                                for c in x['payload'].get('update_queue',[]))]
        if sources:
            manager._call_update_llm(UPDATE_PROMPT,entry,sources)
    manager.generate_response=original
    requests={tuple(m['content'] for m in p):p for p in prompts.values()}
    ready=prepare_outputs(gen,ns,[(p,None) for p in sorted(requests.values(),key=lambda p:p[1]['content'])],'update')
    seen=[]
    def replay(messages,**options):
        key=tuple(m['content'] for m in messages)
        seen.append(key)
        return ready[key]
    manager.generate_response=replay
    memory.offline_update_all_entries(score_threshold=.9)
    manager.generate_response=original
    if Counter(seen)!=Counter(tuple(m['content'] for m in p) for p in prompts.values()):
        raise ValueError('Different update requests on replay')
    entries=memory.embedding_retriever.get_all()
    after={str(x['id']):x['payload'] for x in entries}
    actions={}
    for key,p in prompts.items():
        decision=json.loads(ready[tuple(m['content'] for m in p)][0])
        actions[key]=decision
        if decision['action']=='delete':
            if key in after:
                raise ValueError('Delete failed')
        elif after[key]['memory']!=(decision['new_memory'] if decision['action']=='update' else before[key]['memory']):
            raise ValueError('Update failed')
    stamp(Path(ns+'-post.json'),dict(actions=actions,entries=after))
    return entries,dict(Counter(x['action'] for x in actions.values()))


def run(out):
    start=time.perf_counter()
    cohort=read_json(out/'cohort.json')
    model,tok,info=load(LLM)
    if info!=read_json(out/'protocol.json')['model']:
        raise ValueError('Reader mismatch')
    gen=Generate(model,tok,out)
    native,add,create=setup(out,tok)
    # The author's vector-only path imports spaCy but never calls it.
    sys.modules.setdefault('spacy',ModuleType('spacy'))
    import search_locomo as search
    samples=search.parse_locomo_dataset(DATA)
    from lightmem.memory.utils import clean_response
    build=[]
    questions=[]
    for ns,spec in cohort['cohorts'].items():
        plan=read_json(Path(ns+'-plan.json'))
        rows=[(m,allowed) for group in plan['groups'] for m,allowed in
              zip(group['messages'],group['conversion']['valid_source_ids'],strict=True)]
        if len(rows)!=plan['requests'] or any(p[0]['content']!=add.METADATA_GENERATE_PROMPT_locomo for p,_ in rows):
            raise ValueError('Missing writer inputs')
        ready=prepare_outputs(gen,ns,rows,'extract')
        used=0
        indices=Path('collections-'+str(time.time_ns()))
        indices.mkdir()
        mem=create(ns,indices)
        for group in plan['groups']:
            conversion=group['conversion']
            conversion['topic_id_map']={int(k):v for k,v in conversion['topic_id_map'].items()}
            conversion['logger']=mem.logger
            replies=[]
            for p in group['messages']:
                text,usage=ready[tuple(m['content'] for m in p)]
                facts=clean_response(text)
                transport.checked_facts(text)
                if len(facts)!=transport.checked_facts(text)[2]:
                    raise ValueError('Dropped facts')
                for item in facts:
                    item['entry_type']='factual'
                replies.append(dict(input_prompt=p,output_prompt=text,cleaned_result=facts,usage=usage))
            used+=transport.write_verified_session(mem,native,replies,conversion)
        if len(mem.embedding_retriever.get_all())!=used:
            raise ValueError('Incomplete Qdrant index')
        entries,actions=update(gen,ns,mem)
        retriever=search.VectorRetriever(mem.text_embedder)
        sample=samples[spec['profile']]
        assert sample['sample_id']==ns
        for idx in spec['indices']:
            q=sample['qa'][idx]
            if int(q['category'])==5:
                continue
            found=search.retrieve_combined(entries,retriever,q['question'],60)
            if len(found)!=60:
                raise ValueError('Missing combined top 60')
            prompt=search.build_prompt_with_speaker_memories(q['question'],found)
            questions.append(dict(ns=ns,index=idx,category=q['category'],question=q['question'],
                    messages=[dict(role='system',content=prompt)],evidence=found))
        build.append(dict(ns=ns,turns=plan['turns'],directory=str(indices),indexed=used,
                          final=len(entries),actions=actions,cumulative_seconds=time.perf_counter()-start))
        print('LIGHTMEM_BUILT',build[-1],flush=True)
        mem.embedding_retriever.client.close()
        stamp(Path('build.json'),build)
        stamp(Path('retrieval.json'),questions)
    answer(out,cohort,gen,questions,start)


def answer(out,cohort,gen,questions,start):
    if len(questions)!=96 or len({(q['ns'],q['index']) for q in questions})!=96:
        raise ValueError('Incorrect answer cohort')
    for q in questions:
        if len(q['messages'])!=1 or q['messages'][0]['role']!='system' or len(q['evidence'])!=60:
            raise ValueError('Unexpected LightMem prompt or evidence')
        # Qwen3.5 requires a user turn even when the upstream prompt is system-only.
        q['messages'].append(dict(role='user',content=''))
    for i in range(0,len(questions),4):
        block=questions[i:i+4]
        replies=gen.batch('lightmem/answer',f'{i:03}',[q['messages'] for q in block])
        for q,text in zip(block,replies,strict=True):
            q['prediction']=text
    stamp(Path('predictions.json'),questions)
    up=author(out,cohort)
    source=up.loader.load_locomo_dataset(DATA)
    for q in questions:
        qa=source[cohort['cohorts'][q['ns']]['profile']].qa[q['index']]
        if qa.question!=q['question'] or qa.category!=q['category']:
            raise ValueError('Author loaders disagree on question')
        q['reference'],q['metrics']=up.utils.score_prediction(q['prediction'],qa)
    stamp(Path('scores.json'),dict(questions=questions,finished=now(),seconds=time.perf_counter()-start,
                                    transport='Original system prompt plus empty user turn for Qwen3.5.',
                                    f1=100*sum(q['metrics']['f1'] for q in questions)/96))


if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    if len(sys.argv)==4 and sys.argv[2]=='--qa':
        t=time.perf_counter()
        folder=out/'lightmem'
        if digest(folder/'retrieval.json')!=sys.argv[3] or digest(DATA)!=read_json(out/'cohort.json')['source_sha256']:
            raise ValueError('Frozen retrieval or LoCoMo file changed')
        model,tok,info=load(LLM)
        if info!=read_json(out/'protocol.json')['model']:
            raise ValueError('Reader changed')
        os.chdir(folder)
        answer(out,read_json(out/'cohort.json'),Generate(model,tok,out),read_json(folder/'retrieval.json'),t)
    else:
        run(out)
