"""Descriptive sparse-cue and reuse breakdowns on frozen tool choices, never rank inputs."""
from pathlib import Path
import json
from datetime import datetime
from time import perf_counter
from .workflow_trial.evaluate import summarize,DEST,read,ROOT,RUN,sha,save
from associative_memory.workflow_rank import words


def main():
    start=perf_counter()
    cases=read(RUN/'hold.inputs.json')
    scores=read(RUN/'evaluated.json')
    pred=[json.loads(line) for line in (RUN/'rankings.jsonl').read_bytes().splitlines()]
    group={}
    for x,y,p in zip(cases,scores,pred,strict=True):
        assert x['id']==y['id']==p['id']
        n=sum(any(a['name']==y['truth'] for a in turn['actions']) for e in x['history'] for turn in e)
        assert n>0
        terms=len(words(x['query']))
        flags=['one_use' if n==1 else 'multiple_uses',
               'short' if terms<=10 else 'medium' if terms<=20 else 'long',
               'no_overlap' if all(z['name_overlap']==0 for z in p['features'].values()) else 'some_overlap']
        for flag in flags:
            group.setdefault(flag,[]).append(y)
    result={k:summarize(v,True) for k,v in group.items()}
    summary=dict(recorded=datetime.now().astimezone().isoformat(),seconds=perf_counter()-start,
        status='post-hoc exploratory diagnostic only',metrics=result,primary=sha(DEST),
        notes='One vs multiple counts distinct earlier turns using the target name, across visible history. '
              'This requires the hidden answer so cannot gate inference. Short <=10 tokens after regex normalization, '
              'medium 11-20, long >20. Name overlap ignores argument keys. Do not use these slices for selection.',
        model_calls=0,api_yuan=0,input_tokens=0,output_tokens=0,code=sha(Path(__file__)),
        artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in [RUN/'hold.inputs.json',RUN/'evaluated.json',RUN/'rankings.jsonl']})
    dest=DEST.with_name('workflow-cue-slices-20261214.json')
    if dest.exists():
        for k in ('recorded','seconds'):
            summary[k]=read(dest)[k]
    save(dest,summary)
    for k,v in result.items():
        print(k,v['n'],v['methods']['content']['correct'],v['methods']['dynamic']['correct'],
              v['methods']['content']['delta95_points'])
    print(sha(dest))


if __name__=='__main__':
    main()
