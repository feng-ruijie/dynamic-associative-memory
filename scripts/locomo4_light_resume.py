"""Finish untouched questions first. Audit exhausted answers separately from valid predictions."""
import os
from pathlib import Path
import sys
import time

from locomo4 import Generate, LLM, load, read_json, stamp, digest, now
from locomo4_light_run import answer


def resume(out, expected):
    start=time.perf_counter()
    os.chdir(out/'lightmem')
    if digest(Path('retrieval.json'))!=expected:
        raise ValueError('Retrieval snapshot changed')
    model,tok,info=load(LLM)
    if info!=read_json(out/'protocol.json')['model']:
        raise ValueError('Reader changed')
    gen=Generate(model,tok,out)
    questions=read_json(Path('retrieval.json'))
    pending=[]
    for i in range(0,len(questions),4):
        block=questions[i:i+4]
        prompts=[q['messages']+[dict(role='user',content='')] for q in block]
        tag=f'{i:03}'
        path=Path('answer')/(tag+'.retry')
        if not path.with_suffix('.json').exists() and path.exists() and len(read_json(path)['attempts'])==3:
            pending.append((path,prompts))
            continue
        try:
            gen.batch('lightmem/answer',tag,prompts)
        except RuntimeError as e:
            if not str(e).startswith('Invalid outputs:'):
                raise
            pending.append((path,prompts))
    print(now(),'untouched batches complete, outstanding',len(pending),flush=True)
    failed=[]
    for path,prompts in pending:
        record=read_json(path)
        values=[None]*len(prompts)
        for b in record['attempts']:
            for r in b['rows']:
                assert r['messages']==prompts[r['index']]
                if not r.get('error') and r['finish']=='eos':
                    values[r['index']]=r['text']
        for i,text in enumerate(values):
            if text is not None:
                continue
            b=gen.infer([prompts[i]],16000)
            r=b['rows'][0]
            r['index']=i
            record['attempts'].append(b)
            if r['finish']=='eos' and r['text']:
                values[i]=r['text']
            else:
                r['error']='No complete response at 16000; count as generation failure'
                failed.append(dict(position=int(path.stem)+i,tag=path.stem,attempts=len(record['attempts'])))
                values[i]=''
            print(now(),path,i,r['finish'],r['output_tokens'],flush=True)
        record['results']=values
        if any(not v for v in values):
            stamp(path.with_suffix('.exhausted'),record)
        else:
            stamp(path.with_suffix('.json'),record)
    stamp(Path('exhausted.json'),failed)
    if failed:
        original=gen.batch
        def lookup(phase,tag,prompts):
            file=Path('answer')/(tag+'.exhausted')
            if not file.exists():
                return original(phase,tag,prompts)
            rec=read_json(file)
            assert [r['messages'] for r in rec['attempts'][0]['rows']]==prompts
            return rec['results']
        gen.batch=lookup
    answer(out,read_json(out/'cohort.json'),gen,questions,start)


if __name__=='__main__':
    resume(Path(sys.argv[1]).resolve(),sys.argv[2])
