"""Anonymous first-reply controls. The same candidate IDs are used for all prompts."""
from pathlib import Path
from collections import defaultdict,Counter
from time import perf_counter
import numpy as np
from .cold_reader import READER,ARMS,load,sample,verify,read,sha,save,now
from .reader_score import decode
from .score import paired
from scripts.return_study.grade import read_answers
from scripts.return_study.paths import receipt


def main():
    start=perf_counter()
    answers,elapsed=read_answers(READER)
    matrix,_,heads=verify()
    queries=read(READER/'input.json')
    links=read(READER/'evidence.json')
    labels=load('unseen')
    assert [(q['id'],q['index']) for q in queries]==sample(labels)
    mapping={(r['key'],r['method']):r['job'] for r in links}
    assert len(mapping)==len(answers)==len(links)
    scores=[]
    token=defaultdict(Counter)
    gap=[]
    for q in queries:
        i=q['index']
        row=labels[i]
        options=q['options']
        truth={j for j,k in enumerate(row['order']) if k in row['eligible']}
        tests={}
        for arm in [*ARMS,'static','siblings','transfer']:
            if arm in ARMS:
                record=answers[mapping[q['id'],arm]]
                pick=decode(record,options)
                token[arm].update(n=1,input_tokens=record['input_tokens'],output_tokens=record['output_tokens'],
                                  invalid=int(not pick),capped=int(record['finish']=='length'))
            else:
                pick=matrix[i,heads.index(arm)].tolist()
                assert set(pick)<=set(options.values())
            tests[arm]=dict(predicted=pick,top1=bool(pick and pick[0] in truth),top3=bool(truth&set(pick)))
        gap.append(answers[mapping[q['id'],'peer']]['input_tokens']-
                   answers[mapping[q['id'],'placebo']]['input_tokens'])
        scores.append(dict(key=q['id'],repo=row['repo'],index=i,tests=tests))
    save(READER/'score.json',scores)
    by_repo=np.array([r['repo'] for r in scores])
    stats={}
    for key in ('top1','top3'):
        hits={arm:np.array([int(r['tests'][arm][key]) for r in scores]) for arm in scores[0]['tests']}
        contrasts={'peer-placebo':('peer','placebo'),'peer-base':('peer','base'),
                 'guided-peer':('guided','peer'),'guided-transfer':('guided','transfer')}
        stats[key]=dict(counts={k:int(v.sum()) for k,v in hits.items()},
            macro={k:100*float(np.mean([v[by_repo==g].mean() for g in sorted(set(by_repo))])) for k,v in hits.items()},
            pp={k:paired(by_repo,100*(hits[a]-hits[b])) for k,(a,b) in contrasts.items()})
        print(key,stats[key])
    receipt(READER/'report.json',dict(n=len(scores),results=stats,token=token,decode_seconds=elapsed,
             equal_input=sum(v==0 for v in gap),max_token_difference=max(map(abs,gap)),
             script=sha(Path(__file__)),output=sha(READER/'score.json'),
             environment=read(READER/'environment-0.json'),cost=read(READER/'finished.json'),
             seconds=perf_counter()-start,done=now()))


if __name__=='__main__':
    assert __debug__
    main()
