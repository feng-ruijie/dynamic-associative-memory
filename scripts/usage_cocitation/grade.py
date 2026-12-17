"""Optional, isolated 4B self-check. Only reads labels after all answers have been frozen."""
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from split import BASE,SOURCE,digest,read,write
from associative_memory.model_cache import canonical
import usage_bf16_build as backend


def run(out):
    start=perf_counter()
    assert (out/'answer.exit').read_text().strip()=='0'
    assert digest(out/'test-inputs.json')==read(out/'sealed.json')['test_inputs']
    assert digest(SOURCE)==read(out/'protocol.json')['source']
    rubric_file=BASE/'judge/rubric.json'
    assert digest(rubric_file)=='ae1243d6cb7aaa0357025f5fec73ab7adffbd3c13f6bcdbf6cf5c61d5b91fbcb'
    candidates=[row for line in (out/'test-outputs.jsonl').read_text(encoding='utf8').splitlines()
                for row in json.loads(line)['rows']]
    prompts={(q['ns'],q['index'],q['context_hash']):q['question'] for q in read(out/'test-inputs.json')}
    assert len(candidates)==len(prompts)==len({tuple(r['key']) for r in candidates})
    assert set(prompts)=={tuple(r['key']) for r in candidates}
    frozen=digest(out/'test-outputs.jsonl')
    source={s['sample_id']:s['qa'] for s in read(SOURCE)}
    rubric=read(rubric_file)['prompt']
    # A malformed reader reply has no strict answer. Score its untouched raw text
    # once as a separate sensitivity check. No correction, parsing repair or retry.
    jobs={}
    for r in candidates:
        ns,i,h=r['key']
        question=prompts[ns,i,h]
        assert question==source[ns][i]['question']
        ans=r['answer'] or r['text']
        data=dict(question=question,reference=str(source[ns][i]['answer']),candidate=ans)
        jobs[ns,i,ans]=[dict(role='system',content=rubric),dict(role='user',content=canonical(data))]
    keys=list(jobs)
    Random(20261213).shuffle(keys)
    model,tok,info=backend.load(backend.LLM)
    assert info['dtype']=='torch.bfloat16'
    file=out/'judge.jsonl'
    assert not file.exists()
    for index in range(0,len(keys),12):
        block=keys[index:index+12]
        messages=[jobs[k] for k in block]
        rows,elapsed=backend.generate(model,tok,messages,4096)
        for r,k,m in zip(rows,block,messages,strict=True):
            value=r['text'].removeprefix('```json').removeprefix('```').removesuffix('```').strip()
            label=None
            try:
                v=json.loads(value)['label']
                if v in ('CORRECT','WRONG'):
                    label=v
            except (ValueError,TypeError,KeyError):
                pass
            r.update(key=k,messages=m,label=label)
        with file.open('a',encoding='utf8') as f:
            f.write(canonical(dict(time=backend.now(),seconds=elapsed,rows=rows))+'\n')
        print('judge',index+len(rows),'/',len(keys),'max',max(r['output_tokens'] for r in rows),
              'unparsed',sum(not r['label'] for r in rows),flush=True)
    assert frozen==digest(out/'test-outputs.jsonl')
    write(out/'judge-model.json',dict(**info,limit=4096,answers=frozen,rubric=digest(rubric_file),
          requests=len(keys),judgments=digest(file),seconds=perf_counter()-start,api_calls=0,
          scope='Secondary only. 4B self-judgment, one per unique question and candidate. Blank strict answers count wrong.'))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
