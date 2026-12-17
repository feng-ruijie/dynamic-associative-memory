"""Run offline 4B support and frozen answer generation. No API clients."""
from contextlib import closing,contextmanager
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import sys
from time import perf_counter

import numpy as np

if __package__:
    from .split import BASE,digest,read,write
else:
    from split import BASE,digest,read,write
from associative_memory.config import Config
from associative_memory.model_cache import SemanticEncoder,canonical
from associative_memory.reader import SHORT_READER,is_refusal
from associative_memory.retrieval import Retriever
from associative_memory.store import Store

PROMPT=SHORT_READER+'\nReturn only one JSON object, with "answer" (string) and "source_ids" (array of up to five exact IDs, without brackets). Cite only evidence used.'
LIMIT=2048
MANUAL={'conv-26':[119,86], 'conv-42':[33,155], 'conv-49':[20,59,121]}
N=36


def check(out,name):
    p=out/name
    if digest(p)!=read(out/'split.json')['hashes'][name]:
        raise ValueError(f'Split changed: {name}')
    return p


@contextmanager
def scenario(out,ns,stage):
    """No questions from the 96 are loaded into the encoder during support or tuning."""
    src=BASE/'project'/ns
    db_path=src/'graph.sqlite'
    build=read(src/'build.json')
    if digest(db_path)!=build['sha256']:
        raise ValueError('Source graph changed')
    encoder=SemanticEncoder(None)
    qfile=src/'queries.npz' if stage=='test' else check(out,'candidate_queries.npz')
    for p in (src/'documents.npz',qfile):
        with np.load(p,allow_pickle=False) as z:
            encoder.memory.update(zip(z['texts'].tolist(),z['vectors'],strict=True))
    with closing(sqlite3.connect(db_path.as_uri()+'?mode=ro',uri=True)) as original,Store(':memory:') as db:
        original.backup(db.conn)
        rid=ns+'__compact_paired'
        if db.state_hash(ns,rid)!=build['state']:
            raise ValueError('Memory state differs')
        cfg=Config(**build['config'])
        assert cfg.budget_tokens==2000 and cfg.evidence_layout=='compact'
        db.create_run('bare',ns,'vector',cfg.to_dict())
        db.create_run('history',ns,'dynamic',cfg.to_dict())
        db.conn.execute('PRAGMA query_only=ON')
        yield db,encoder,cfg
        if db.state_hash(ns,rid)!=build['state'] or db.list_usage_edges('history') or db.get_run('history')['support_step']:
            raise ValueError('Evaluation mutated the graph')
    if digest(db_path)!=build['sha256']:
        raise ValueError('Original snapshot modified')


def parse(response,shown):
    """Invalid or out-of-context citations cannot create any edges. Preserve raw answers."""
    raw=response['text'].strip()
    value=raw.removeprefix('```json').removeprefix('```').removesuffix('```').strip()
    try:
        content=json.loads(value)
        answer=content['answer']
        if not isinstance(answer,str) or not answer.strip():
            raise ValueError('missing answer')
        citations=content.get('source_ids')
    except (TypeError,ValueError,KeyError):
        return dict(answer='',cited=[],status='invalid_answer' if response['finish']=='eos' else 'length')
    if response['finish']!='eos':
        return dict(answer=answer,cited=[],status='length')
    if is_refusal(answer):
        return dict(answer=answer,cited=[],status='refused')
    if (not isinstance(citations,list) or not (1<=len(citations)<=5) or
            any(not isinstance(s,str) or s not in shown for s in citations) or len(set(citations))!=len(citations)):
        return dict(answer=answer,cited=[],status='invalid_citation')
    return dict(answer=answer,cited=citations,status='ok')


def prompts(out,phase,requests):
    import usage_bf16_build as backend
    assert [x.split()[0] for x in (out/'weights.sha256').read_text().splitlines()]==backend.WEIGHTS
    start=perf_counter()
    unique={}
    for r in requests:
        k=(r['ns'],r['index'],r['context_hash'])
        if k in unique:
            assert all(unique[k][field]==r[field] for field in ('question','context','source_ids'))
        else:
            unique[k]=r
    jobs=list(unique.values())
    print('Generation',phase,len(jobs),'different inputs',flush=True)
    model,tok,info=backend.load(backend.LLM)
    info.update(limit=LIMIT,thinking=False,greedy=True,load_seconds=perf_counter()-start)
    batch=5
    path=out/(phase+'-outputs.jsonl')
    done={}
    if path.exists():
        for record in map(json.loads,path.read_text(encoding='utf8').splitlines()):
            for row in record['rows']:
                assert row['messages']==message(unique[tuple(row['key'])])
                done[tuple(row['key'])]=row
    jobs=[r for k,r in unique.items() if k not in done]
    def respond(block):
        import torch
        try:
            return backend.generate(model,tok,[message(r) for r in block],LIMIT)
        except torch.OutOfMemoryError:
            if len(block)==1:
                raise
        torch.cuda.empty_cache()
        mid=len(block)//2
        print('Out of memory before returning batch, split into smaller batches',len(block),flush=True)
        a,x=respond(block[:mid])
        b,y=respond(block[mid:])
        return a+b,x+y
    for offset in range(0,len(jobs),batch):
        block=jobs[offset:offset+batch]
        responses,elapsed=respond(block)
        for case,value in zip(block,responses,strict=True):
            key=(case['ns'],case['index'],case['context_hash'])
            value.update(key=key,messages=message(case),**parse(value,case['source_ids']))
            done[key]=value
        with path.open('a',encoding='utf8') as stream:
            stream.write(canonical(dict(time=backend.now(),seconds=elapsed,rows=responses))+'\n')
        print(phase,len(done),'/',len(unique),'max',max(r['output_tokens'] for r in responses),
              'seconds',round(elapsed,2),'status',[r['status'] for r in responses],flush=True)
    assert done.keys()==unique.keys()
    write(out/(phase+'-model.json'),dict(**info,unique=len(unique),logical=len(requests),api_calls=0,
                                      seconds=perf_counter()-start,finished=backend.now()))


def message(r):
    return [dict(role='system',content=PROMPT),dict(role='user',content=r['context']+'\nQuestion: '+r['question'])]


def train(out):
    support=read(check(out,'support.json'))
    before=perf_counter()
    selected={ns:[r for r in rows if r['index'] not in MANUAL[ns]][:N] for ns,rows in support.items()}
    assert all(len(qs)==N and all(set(r)=={'ns','index','question'} for r in qs) for qs in selected.values())
    plan=dict(training=selected,additional_exclusions=MANUAL,reader=PROMPT,limit=LIMIT,
              rule='After screening, remove potentially revealing or overlapping prompts by inspection of text '
                   'only. Use first 36 surviving requests per conversation. No labels. Train on metadata-only retrieval.',
              hashes={name:digest(out/name) for name in ('split.json','pilot.py','split.py','usage_bf16_build.py')},
              graphs={ns:digest(BASE/'project'/ns/'graph.sqlite') for ns in selected})
    lock=out/'training-plan.json'
    if lock.exists():
        assert read(lock)==plan
    else:
        write(lock,plan)
    path=out/'support-inputs.json'
    if not path.exists():
        pending=[]
        for ns,rows in selected.items():
            with scenario(out,ns,'support') as (db,enc,cfg):
                engine=Retriever(db,enc,cfg)
                for step,r in enumerate(rows,1):
                    result=engine.retrieve('bare',r['question'])
                    pending.append(dict(**r,step=step,**{k:result[k] for k in
                              ('context','source_ids','selected_ids','context_hash','context_tokens','seeds')}))
            print(ns,'support retrieval complete',flush=True)
        write(path,pending)
        write(out/'support-cost.json',dict(seconds=perf_counter()-before,inputs=digest(path)))
    assert digest(path)==read(out/'support-cost.json')['inputs']
    prompts(out,'support',read(path))


if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    if sys.argv[2]=='train':
        train(out)
    elif sys.argv[2]=='test':
        assert digest(out/'test-inputs.json')==read(out/'sealed.json')['test_inputs']
        prompts(out,'test',read(out/'test-inputs.json'))
    else:
        raise ValueError(sys.argv[2])
