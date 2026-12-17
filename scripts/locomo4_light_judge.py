"""Supplementary same-model LightMem judge on the complete, frozen first-pass answer file."""
import sys
import time
from pathlib import Path
from types import SimpleNamespace as Obj
from collections import Counter
from locomo4 import LIGHT, LLM, now, digest, read_json, stamp, load
from locomo4_first import First


def run(root):
    start=time.perf_counter()
    frozen=root/'first/lightmem/scores.json'
    assert digest(frozen)=='b3758930b2547337c75fe5e2abdb07ca4b9b0d5c9d2017800e6671c096a03535'
    sys.path.insert(0,str(LIGHT/'experiments/locomo'))
    import llm_judge
    assert digest(llm_judge.__file__)==read_json(root/'lightmem/settings.json')['source']['llm_judge.py']
    qs=read_json(frozen)['questions']
    assert len(qs)==96
    folder=root/'first/self_judge'
    folder.mkdir(exist_ok=True)
    stamp(folder/'plan.json',dict(start=now(),score_sha256=digest(frozen),script=digest(Path(__file__)),
          author_sha256=digest(llm_judge.__file__),method='Author evaluate_llm_judge with a local JSON-object '
          'transport. Single attempt, temperature 0. Same 4B model, not an independent semantic judge.'))
    model,tok,info=load(LLM)
    assert info==read_json(root/'protocol.json')['model']
    engine=First(model,tok,root)
    labels=[]
    # Isolate long prompts to keep padded batches in memory without shortening any answers.
    order=sorted(range(len(qs)),key=lambda i:len(qs[i]['prediction']))
    groups=[order[i:min(i+12,95)] for i in range(0,95,12)]+[order[95:]]
    for group in groups:
        prompts=[[dict(role='user',content=llm_judge.ACCURACY_PROMPT.format(question=qs[i]['question'],
                    gold_answer=qs[i]['reference'],generated_answer=qs[i]['prediction']))] for i in group]
        tag=f'{len(labels):03}'
        outputs=engine.batch('self_judge/requests',tag,prompts,temperature=0.,schema={'type':'object'},strict=True)
        for i,msg,output in zip(group,prompts,outputs,strict=True):
            q=qs[i]
            def create(**kwargs):
                assert kwargs==dict(model=LLM,messages=msg,response_format={'type':'json_object'},temperature=0.)
                return Obj(choices=[Obj(message=Obj(content=output))])
            client=Obj(chat=Obj(completions=Obj(create=create)))
            error=None
            try:
                score=llm_judge.evaluate_llm_judge(q['question'],q['reference'],q['prediction'],client,LLM)
            except (TypeError,ValueError,KeyError) as exc:
                # Same fallback as the author's search_locomo.process_sample.
                error=str(exc)
                score=0
            labels.append(dict(position=i,ns=q['ns'],index=q['index'],category=q['category'],
                              output=output,label=score,error=error))
    labels.sort(key=lambda x:x['position'])
    assert [x['position'] for x in labels]==list(range(96))
    counts=Counter(x['category'] for x in labels if x['label'])
    result=dict(end=now(),seconds=time.perf_counter()-start,model=info,
                correct=sum(counts.values()),correct_by_category=dict(counts),
                failures=sum(bool(x['error']) for x in labels),rows=labels)
    stamp(folder/'result.json',result)
    print('Self-judge',result['correct'],counts,result['failures'],flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
