"""First outputs only. Never examine scores, output validity or answers when selecting a receipt."""
from collections import defaultdict,Counter
import contextlib
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
from types import ModuleType

from locomo4 import (DATA, LLM, Generate, author, canonical, digest, load, now, read_json, stamp)


def old_batch(base,phase,tag):
    file=base/phase/(str(tag)+'.json')
    if not file.exists():
        file=file.with_suffix('.retry')
    if file.exists():
        return read_json(file)['attempts'][0]
    return None


class First(Generate):
    def __init__(self,model,tok,base):
        super().__init__(model,tok,base/'first')
        self.base=base

    def batch(self,phase,tag,messages,temperature=0.,schema=None,limit=4096,strict=False,**kw):
        path=self.out/phase/(tag+'.json')
        path.parent.mkdir(parents=True,exist_ok=True)
        identity=sha256(canonical([messages,temperature,schema,limit,strict]).encode()).hexdigest()
        if path.exists():
            cached=read_json(path)
            if identity!=cached['key']:
                raise ValueError(f'Changed request {path}')
            return cached['results']
        old=old_batch(self.base,phase,tag)
        if old and (old['temperature']!=temperature or old['constrained']!=strict):
            raise ValueError('Different initial sampler')
        # Keep every unchanged input's first output, even if its batch mates changed.
        same={i:r for i,r in enumerate(old['rows']) if i<len(messages) and r['messages']==messages[i]
              and r['limit']==limit} if old else {}
        if len(same)==len(messages):
            batch=old
        else:
            seed=int(sha256(f'42:{phase}:{tag}:0'.encode()).hexdigest()[:8],16)
            batch=self.infer([m for i,m in enumerate(messages) if i not in same],
                             limit,temperature,schema if strict else None,seed)
            fresh=iter(batch['rows'])
            batch['rows']=[same[i] if i in same else next(fresh) for i in range(len(messages))]
        results=[r['text'] for r in batch['rows']]
        if len(results)!=len(messages):
            raise ValueError('Incomplete return from model')
        for i,r in enumerate(batch['rows']):
            r['index']=i
        stamp(path,dict(key=identity,results=results,attempts=[batch],schema=schema,reused_indices=sorted(same)))
        print(now(),phase,tag,len(results),'replayed',len(same),
              'seconds',round(batch['seconds'],2),'max tokens',max(r['output_tokens'] for r in batch['rows']),
              'stops',dict(Counter(r['finish'] for r in batch['rows'])),file=sys.__stdout__,flush=True)
        return results


def amem(base,co,gen):
    import locomo4_amem as am
    target=gen.out
    up=author(base,co)
    jobs=read_json(base/'amem/inputs.json')
    stamp(target/'amem/inputs.json',jobs)
    for i in range(0,len(jobs),32):
        tag=f'{i:04}'
        batch=old_batch(base,'amem/analyze',tag)
        assert batch and len(batch['rows'])==len(jobs[i:i+32])
        schema=read_json(base/f'amem/analyze/{tag}.json')['schema']
        gen.batch('amem/analyze',tag,[r['messages'] for r in jobs[i:i+32]],.7,schema)
    with (target/'amem/author.log').open('a',encoding='utf8') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
        agents,rec=am.evolve(target,up,gen,co)
        am.evaluate(target,co,up,gen,agents,rec)


def light(base,co,gen):
    from locomo4_light import setup
    start=time.perf_counter()
    target=gen.out
    native,add,create=setup(target,gen.tok)
    sys.modules.setdefault('spacy',ModuleType('spacy'))
    import search_locomo as search
    from lightmem.memory.utils import clean_response
    from lightmem.memory.prompts import UPDATE_PROMPT
    samples=search.parse_locomo_dataset(DATA)
    folder=Path('index-'+str(time.time_ns()))
    folder.mkdir()
    build=[]
    questions=[]
    for ns,spec in co['cohorts'].items():
        plan=read_json(base/'lightmem'/(ns+'-plan.json'))
        messages=[m for g in plan['groups'] for m in g['messages']]
        phase=f'lightmem/{ns}-extract'
        responses=[]
        for pos in range(0,len(messages),10):
            tag=f'{pos:04}'
            old=old_batch(base,phase,tag)
            assert old and [r['messages'] for r in old['rows']]==messages[pos:pos+10]
            responses.extend(gen.batch(phase,tag,messages[pos:pos+10],limit=16000))
        mem=create(ns,folder)
        cur=0
        empty=[]
        for g in plan['groups']:
            conversion=g['conversion']
            conversion['topic_id_map']={int(k):v for k,v in conversion['topic_id_map'].items()}
            conversion['logger']=mem.logger
            replies=[]
            for prompt in g['messages']:
                # Same wrapper as _extract_with_prompt: an exception yields an empty segment.
                try:
                    facts=clean_response(responses[cur])
                    for fact in facts:
                        fact['entry_type']='factual'
                except Exception as exc:
                    print('AUTHOR_PARSE_ERROR',ns,cur,repr(exc),flush=True)
                    facts=[]
                if not facts:
                    empty.append(cur)
                replies.append(dict(input_prompt=prompt,output_prompt=responses[cur],
                                    cleaned_result=facts,entry_type='factual'))
                cur+=1
            notes=native.convert_extraction_results_to_memory_entries(extracted_results=replies,**conversion)
            mem.offline_update(notes)
        assert cur==len(messages)
        mem.construct_update_queue_all_entries()
        entries=mem.embedding_retriever.get_all()
        stamp(Path(ns+'-pre.json'),{str(x['id']):x['payload'] for x in entries})
        manager=mem.manager
        prompts={}
        def capture(messages,**kw):
            prompts[canonical(messages)]=messages
            return '{"action":"ignore"}',{}
        manager.generate_response=capture
        for entry in entries:
            sources=[x for x in entries if any(c['id']==entry['id'] and c['score']>=.9
                       for c in x['payload'].get('update_queue',[]))]
            if sources:
                manager._call_update_llm(UPDATE_PROMPT,entry,sources)
        # Match on the entire update input, not on old IDs or positions. UUIDs change on rebuild.
        ready={}
        phase=f'lightmem/{ns}-update'
        for p in sorted((base/phase).glob('*.json')):
            for r in read_json(p)['attempts'][0]['rows']:
                k=canonical(r['messages'])
                if k in prompts:
                    ready.setdefault(k,r)
        reused=len(ready)
        pending=sorted(set(prompts)-ready.keys())
        for i in range(0,len(pending),14):
            keys=pending[i:i+14]
            tag='missing-'+f'{i:04}'
            gen.batch(phase,tag,[prompts[k] for k in keys],limit=16000)
            for k,r in zip(keys,old_batch(target,phase,tag)['rows'],strict=True):
                ready[k]=r
        stamp(Path(ns+'-updates.json'),list(ready.values()))
        seen=[]
        def replay(messages,**kw):
            k=canonical(messages)
            seen.append(k)
            r=ready[k]
            n,m=r['input_tokens'],r['output_tokens']
            return r['text'],dict(prompt_tokens=n,completion_tokens=m,total_tokens=n+m)
        manager.generate_response=replay
        mem.offline_update_all_entries(score_threshold=.9)
        if set(seen)!=set(prompts):
            raise ValueError('Missing or extra update request')
        final=mem.embedding_retriever.get_all()
        stamp(Path(ns+'-post.json'),{str(x['id']):x['payload'] for x in final})
        retriever=search.VectorRetriever(mem.text_embedder)
        sample=samples[spec['profile']]
        for idx in spec['indices']:
            q=sample['qa'][idx]
            if q['category']==5:
                continue
            found=search.retrieve_combined(final,retriever,q['question'],60)
            if len(found)!=60:
                raise ValueError('Retrieval failed')
            prompt=search.build_prompt_with_speaker_memories(q['question'],found)
            questions.append(dict(ns=ns,index=idx,category=q['category'],question=q['question'],
                           messages=[dict(role='system',content=prompt),dict(role='user',content='')],evidence=found))
        build.append(dict(ns=ns,turns=plan['turns'],directory=str(folder),empty_segments=empty,
                          requests=cur,pre=len(entries),post=len(final),update_requests=len(seen),
                          reused_updates=reused,new_updates=len(pending),cumulative_seconds=time.perf_counter()-start))
        print('FIRST_PASS_INDEX',build[-1],flush=True)
        mem.embedding_retriever.client.close()
        stamp(Path('build.json'),build)
        stamp(Path('retrieval.json'),questions)
    assert len(questions)==96
    for i in range(0,len(questions),4):
        block=questions[i:i+4]
        replies=gen.batch('lightmem/answer',f'{i:03}',[q['messages'] for q in block])
        for q,text in zip(block,replies,strict=True):
            q['prediction']=text
    stamp(Path('predictions.json'),questions)
    up=author(base,co)
    original=up.loader.load_locomo_dataset(DATA)
    for q in questions:
        qa=original[co['cohorts'][q['ns']]['profile']].qa[q['index']]
        assert q['question']==qa.question and q['category']==qa.category
        q['reference'],q['metrics']=up.utils.score_prediction(q['prediction'],qa)
    stamp(Path('scores.json'),dict(questions=questions,recorded=now(),seconds=time.perf_counter()-start,
          f1=100*sum(q['metrics']['f1'] for q in questions)/96))


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    method=sys.argv[2]
    cfg=read_json(root/'protocol.json')
    co=cfg['cohort']
    assert digest(DATA)==co['source_sha256']
    assert all(digest(root/'sources'/n)==h for n,h in co['files'].items())
    dest=root/'first'/method
    dest.mkdir(parents=True,exist_ok=True)
    stamp(dest/'policy.json',dict(start=now(),script=digest(Path(__file__)),base=cfg,
        rule='Freeze the first output per input. No retries for format, length, factual errors, or refusals. '
             'Use native parsing, including ignored malformed extractions and invalid links. '
             'Preserve incomplete outputs in full and flag them. A-MEM evolution, query and answer constrained '
             'by author schema from token one. LightMem system prompt unaltered, plus required empty user turn. '
             'Committed after the initial retry protocol; no score-dependent selection.'))
    model,tok,info=load(LLM)
    assert info==cfg['model']
    gen=First(model,tok,root)
    {'lightmem':light,'amem':amem}[method](root,co,gen)
