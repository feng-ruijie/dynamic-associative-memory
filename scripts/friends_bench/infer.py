"""Greedy reader and isolated, answer-frozen local DialSim judge."""
from pathlib import Path
from time import perf_counter, sleep
from random import Random
from collections import Counter
import json
import sys

if __package__:
    from . import build
else:
    import build


def lines(file):
    return [json.loads(line) for line in file.read_text(encoding='utf8').splitlines()]


def canonical(text):
    return text.lower().strip()


def exact(candidate,ref):
    return canonical(candidate) in (canonical(ref),canonical(ref)+'.')


def parse(text):
    result=canonical(text)
    return result.startswith('correct') if result in ('correct','wrong','correct.','wrong.') else None


def grade_tasks(folder):
    grade=build.read(folder/'grade-input.json')
    assert grade['answers']==build.digest(folder/'answers.jsonl')==build.read(folder/'answers-sealed.json')['answers']
    spec,train,test=build.inputs(folder)
    prompts={q['test_idx']:q['input_prompt'] for q in test}
    assert set(grade['refs'])==set(map(str,prompts))
    rubric=grade['rubric']
    jobs={}
    mapping={}
    for group in lines(folder/'answers.jsonl'):
        for row in group['rows']:
            idx=int(row['key'].split(':')[0])
            answer=row['text']
            reference=grade['refs'][str(idx)]
            if exact(answer,reference):
                mapping[row['key']]='exact'
                continue
            user=rubric['USER_PROMPT'].replace('<<<QUESTION>>>',prompts[idx]).replace(
                        '<<<TRUEANSWER>>>',reference).replace('<<<PREDICTION>>>',answer)
            key=str(idx)+':'+build.sha256(answer.encode()).hexdigest()
            mapping[row['key']]=key
            jobs[key]=dict(key=key,messages=[dict(role='system',content=rubric['SYS_PROMPT']),
                                             dict(role='user',content=user)])
    work=list(jobs.values())
    Random(20261214).shuffle(work)
    return work,mapping


def generate(folder,model,tok,work,stage,limit,chunk):
    import usage_bf16_build as backend
    import torch
    file=folder/(stage+'.jsonl')
    done={}
    request={r['key']:r for r in work}
    assert len(work)==len(request)
    if file.exists():
        for group in lines(file):
            for row in group['rows']:
                k=row['key']
                assert k not in done and row['messages']==request[k]['messages'] and row['limit']==limit
                done[k]=row
    pending=[j for j in work if j['key'] not in done]
    print(build.now(),stage,'jobs',len(work),'pending',len(pending),flush=True)
    def one(block):
        try:
            result,elapsed=backend.generate(model,tok,[r['messages'] for r in block],limit)
        except torch.OutOfMemoryError:
            if len(block)==1:
                raise
            print('OOM before generation returned; splitting batch',len(block),flush=True)
            torch.cuda.empty_cache()
            m=len(block)//2
            one(block[:m])
            one(block[m:])
            return
        for raw,item in zip(result,block,strict=True):
            assert raw['padded_input']+limit<=16000 and raw['output_tokens']<=limit
            raw.update(key=item['key'],messages=item['messages'])
            if stage=='judge':
                raw['label']=parse(raw['text'])
            done[raw['key']]=raw
        with file.open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(time=build.now(),seconds=elapsed,rows=result),
                               ensure_ascii=False,separators=(',',':'))+'\n')
        print(build.now(),stage,len(done),'/',len(work),'longest',max(x['output_tokens'] for x in result),
              'stops',dict(Counter(x['finish'] for x in result)),flush=True)
    for i in range(0,len(pending),chunk):
        one(pending[i:i+chunk])
    if not file.exists():
        file.touch()
    assert done.keys()==request.keys()


def run(folder):
    import usage_bf16_build as backend
    start=perf_counter()
    spec,_,_=build.inputs(folder)
    sealed=build.read(folder/'retrieval-sealed.json')
    assert all(build.digest(folder/p)==h for p,h in sealed['hashes'].items())
    assert (folder/'retrieve.exit').read_text().strip()=='0'
    work=build.read(folder/'requests.json')
    assert len(work)==sealed['distinct']
    if not (folder/'inference-lock.json').exists():
        build.write(folder/'inference-lock.json',dict(time=build.now(),reader=build.digest(folder/'infer.py'),
                     sealed=build.digest(folder/'retrieval-sealed.json'),backend=build.digest(folder/'usage_bf16_build.py'),
                     judge='No invalid-verdict resampling. Local 4B greedy self-judge. Exact matches bypass judge.'))
    lock=build.read(folder/'inference-lock.json')
    assert lock['reader']==build.digest(folder/'infer.py') and lock['sealed']==build.digest(folder/'retrieval-sealed.json')
    model,tok,info=backend.load(backend.LLM)
    info.update(load_seconds=perf_counter()-start,thinking=False,greedy=True,api_calls=0)
    if not (folder/'answers-sealed.json').exists():
        assert not (folder/'grade-input.json').exists()
        generate(folder,model,tok,work,'answers',spec['config']['answer_output_limit'],12)
        build.write(folder/'answers-sealed.json',dict(answers=build.digest(folder/'answers.jsonl'),time=build.now(),
                    model=info,seconds=perf_counter()-start,jobs=len(work),lock=build.digest(folder/'inference-lock.json')))
    print('ANSWERS SEALED',build.digest(folder/'answers.jsonl'),flush=True)
    for t in range(300):
        if (folder/'grade-input.json').exists():
            break
        sleep(2)
    else:
        print('No rubric received. Resume judge after staging grade-input.json.')
        return
    grading=perf_counter()
    tasks,usage=grade_tasks(folder)
    if not (folder/'grade-map.json').exists():
        build.write(folder/'grade-map.json',usage)
    assert build.read(folder/'grade-map.json')==usage
    generate(folder,model,tok,tasks,'judge',spec['config']['judge_output_limit'],16)
    assert build.digest(folder/'answers.jsonl')==build.read(folder/'answers-sealed.json')['answers']
    build.write(folder/'done.json',dict(time=build.now(),model=info,judge_jobs=len(tasks),
                seconds=perf_counter()-start,judge_seconds=perf_counter()-grading,
                hashes={k:build.digest(folder/k) for k in ('inference-lock.json','answers-sealed.json',
                    'answers.jsonl','judge.jsonl','grade-map.json','grade-input.json')}))
    print(build.now(),'DONE',flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
