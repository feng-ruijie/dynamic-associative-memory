"""Invoke the pinned evaluate_dataset; prefetch only independent per-turn analyses."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as Obj
import contextlib
import json
import time
from ds_core import RUN,DATA,MODEL,read,write,now,output,assigned,Client,snapshot,Halt,digest


def run(api,up,ns,folder):
    spec=api.plan['cohort'][ns]
    sid=spec['profile']
    indices=spec['indices']
    samples=up.loader.load_locomo_dataset(DATA)
    turns=[t for s in samples[sid].conversation.sessions.values() for t in s.turns]
    assert len(turns)==spec['turns']
    start=time.perf_counter()
    pending=[]
    def capture(**req):
        pending.append(req)
        return Obj(choices=[Obj(message=Obj(content='{"keywords":[],"tags":[],"context":""}'))])
    controller=up.core.LLMController(backend='ollama',model=MODEL)
    up.core.completion=capture
    for t in turns:
        up.core.MemoryNote.analyze_content('Speaker '+t.speaker+'says : '+t.text,controller)
    assert len(pending)==len(turns)
    def complete(req,phase,idx):
        return api.call('amem',ns,phase,str(idx),req['messages'],req['temperature'],4096,
                        schema=req['response_format']['json_schema']['schema'])
    def prefetch(i):
        complete(pending[i],'analysis',i)
    # The first request is a real input in this run and is retained just like all later inputs.
    prefetch(0)
    snapshot('amem',ns,stage='analysis',completed=1)
    with ThreadPoolExecutor(max_workers=10) as pool:
        for i in range(1,len(turns),50):
            list(pool.map(prefetch,range(i,min(len(turns),i+50))))
            snapshot('amem',ns,stage='analysis',completed=min(i+50,len(turns)))
    verified=[]
    cursor={'turn':0,'question':None}
    ranking=[]
    contexts=[]
    def select(seq):
        if isinstance(seq[0],up.loader.LoCoMoSample):
            yield sid,seq[sid]
        else:
            assert isinstance(seq[0],up.loader.QA)
            for i in indices:
                cursor['question']=i
                yield i,seq[i]
    def proxy(**req):
        fields=req['response_format']['json_schema']['schema']['properties']
        if 'should_evolve' in fields:
            phase='evolution'
        elif 'context' in fields:
            phase='analysis'
        elif 'answer' in fields:
            phase='answer'
        else:
            phase='query'
        i=cursor['turn'] if phase in ('analysis','evolution') else cursor['question']
        if phase=='analysis' and pending[i]['messages']!=req['messages']:
            raise Halt('Prefetch mismatch')
        row=complete(req,phase,i)
        verified.append([phase,i,row['request_sha256']])
        if phase=='evolution':
            cursor['turn']+=1
            snapshot('amem',ns,stage='evolution',completed=i+1,elapsed=time.perf_counter()-start)
        elif phase=='answer':
            snapshot('amem',ns,stage='answer',completed=indices.index(i)+1)
        return Obj(choices=[Obj(message=Obj(content=output(row)))])
    search=up.core.SimpleEmbeddingRetriever.search
    retrieve=up.api.advancedMemAgent.retrieve_memory
    def observed(self,query,k=5):
        ids=search(self,query,k)
        if k==10:
            ranking.append(dict(index=cursor['question'],indices=[int(x) for x in ids],
                                sources=[turns[int(x)].dia_id for x in ids],keywords=query))
        return ids
    def log_context(self,content,k=10):
        evidence=retrieve(self,content,k=k)
        contexts.append(evidence)
        return evidence
    up.api.enumerate=select
    up.core.completion=proxy
    up.core.SimpleEmbeddingRetriever.search=observed
    up.api.advancedMemAgent.retrieve_memory=log_context
    fresh=folder/f'verification-{time.time_ns()}'
    fresh.mkdir()
    up.api.__file__=str(fresh/'test_advanced.py')
    try:
        scores=up.api.evaluate_dataset(str(DATA),MODEL,str(fresh/'scores.json'),backend='ollama',
                                     seed=42,retrieve_k=10,legacy_c5_reference=False,refresh_index=False)
    finally:
        up.core.SimpleEmbeddingRetriever.search=search
        up.api.advancedMemAgent.retrieve_memory=retrieve
        write(fresh/'requests.json',verified)
        write(fresh/'ranked.json',ranking)
    assert not scores['cached_samples'] and len(verified)==2*len(turns)+2*len(indices)
    assert len(set((t,i) for t,i,k in verified))==len(verified)
    rows=[]
    for idx,r,rank,text in zip(indices,scores['individual_results'],ranking,contexts,strict=True):
        assert r['question']==samples[sid].qa[idx].question and rank['index']==idx and r['sample_id']==sid
        rows.append(dict(ns=ns,index=idx,category=r['category'],question=r['question'],
                         prediction=r['prediction'],references=rank,context=text,source_metrics=r['metrics']))
    write(folder/'answers.json',rows)
    snapshot('amem',ns,stage='complete',n=len(rows),turns=len(turns),native_failures=scores['llm_failures'],
             parse_errors=scores['answer_parse_errors'],elapsed=time.perf_counter()-start,verification=fresh.name)


if __name__=='__main__':
    client=Client()
    from locomo4 import author
    cohort=read(RUN/'cohort.json')
    assert all(digest(RUN/'sources'/n)==h for n,h in cohort['files'].items())
    up=author(RUN,cohort)
    for ns in assigned('amem'):
        folder=RUN/'amem'/ns
        folder.mkdir(exist_ok=True,parents=True)
        if not (folder/'answers.json').is_file():
            with (folder/'author.log').open('a',encoding='utf8') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
                run(client,up,ns,folder)
