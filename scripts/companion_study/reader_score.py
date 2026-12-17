"""Exact first-response comparison on anonymous, fixed candidate sets."""
from pathlib import Path
from time import perf_counter
from collections import defaultdict,Counter
from .audit import verify
from .reader import OUT,ARMS,sample
from .prepare import load
from .collect import read,sha,save,now
from scripts.return_study.paths import receipt
from scripts.return_study.grade import parse,read_answers,compare


def decode(raw,available):
    d=parse(raw['output'])
    if raw['finish']!='eos' or not d or set(d)!={'order'}:
        return []
    o=d['order']
    if type(o) is not list or len(o)!=3 or not all(type(k) is str and k in available for k in o):
        return []
    return [available[k] for k in o] if len(set(o))==3 else []


def evaluate():
    start=perf_counter()
    data,elapsed=read_answers(OUT)
    links=read(OUT/'evidence.json')
    mapping={(r['key'],r['method']):r['job'] for r in links}
    assert len(mapping)==len(data)==len(links)
    records=load('test')
    inputs=read(OUT/'input.json')
    assert [(z['id'],z['index']) for z in inputs]==sample(records)
    pred,_,names=verify()
    scored=[]
    totals=defaultdict(Counter)
    roles=(*ARMS,'cpu','cpu_counts','cpu_direct')
    for z in inputs:
        i=z['index']
        row=records[i]
        ids=z['options']
        targets={j for j,k in enumerate(row['order']) if k in row['eligible']}
        metric={}
        for k in roles:
            if k in ARMS:
                result=data[mapping[z['id'],k]]
                chosen=decode(result,ids)
                totals[k].update(in_tokens=result['input_tokens'],out_tokens=result['output_tokens'],
                          invalid=int(not chosen),length=int(result['finish']=='length'))
            else:
                head={'cpu':'complete','cpu_counts':'cohort','cpu_direct':'direct'}[k]
                chosen=pred[i,names.index(head)].tolist()
                assert set(chosen)<=set(ids.values())
            metric[k]=dict(indices=chosen,top1=bool(chosen and chosen[0] in targets),
                           top3=bool(set(chosen)&targets),found=len(set(chosen)&targets))
        scored.append(dict(id=z['id'],index=i,domain=z['repo'],metrics=metric,
                     accessible=bool(set(ids.values())&targets),linked=bool(row['linked'])))
    save(OUT/'scored.json',scored)
    reports={}
    for part in ('all','linked','new','accessible'):
        subset=[r for r in scored if part=='all' or (not r['linked'] if part=='new' else r[part])]
        metrics={k:{goal:sum(int(r['metrics'][k][goal]) for r in subset)
                   for goal in ('top1','top3','found')} for k in roles}
        comparisons={}
        for a,b in [('history','direct'),('history','counts'),('history','cpu'),
                    ('estimate','history'),('estimate','cpu')]:
            comparisons[a+'-'+b]=compare([r['metrics'][a]['top3'] for r in subset],
                                        [r['metrics'][b]['top3'] for r in subset],subset)
        reports[part]=dict(n=len(subset),scores=metrics,paired_pp=comparisons)
        print(part,len(subset),[metrics[k]['top3'] for k in roles])
    receipt(OUT/'report.json',dict(done=now(),seconds=perf_counter()-start,results=reports,
            code=sha(Path(__file__)),verification=sha(OUT/'scored.json'),cost=read(OUT/'finished.json'),
            environment=read(OUT/'environment-0.json'),token=totals,decode_seconds=elapsed,
            note='The common roster already includes ranker-chosen candidates. No paths or source code shown. '
                 'Invalid or repeated slots count as misses. The estimate arm receives the CPU top-three support.'))
    print(dict(totals))


if __name__=='__main__':
    assert __debug__
    evaluate()
