"""Rebuild the deployed file API one change at a time, persisting latency and parity."""
from time import perf_counter
from pathlib import Path
from itertools import groupby
import json,sys
import numpy as np
from associative_memory.companion_memory import CompanionMemory, DIGEST
from .common import receipt,sha,now,read
from .public_build import load_cases
from .public_score import validate
from .public_data import OUT,SOURCE,collect


def run():
    start=perf_counter()
    check={}
    for mode in ('seen','new'):
        ranks,score,names=validate(mode)
        slot=names.index('sibling' if mode=='seen' else 'transfer')
        check[mode]=(ranks[:,slot,:],score[:,slot,:])
    streams={mode:groupby(load_cases(mode),key=lambda r:r['repo']) for mode in check}
    latency={'write':[],'seen':[],'new':[]}
    task={k:0 for k in check}
    direct=near=0
    stamp={}
    for (repo,a),(other,b) in zip(streams['seen'],streams['new'],strict=True):
        assert repo==other
        engine=CompanionMemory()
        path=SOURCE/(collect.slug(repo)+'.jsonl')
        assert sha(path)==read(path.with_suffix('.json'))['data']
        by_step={'seen':{z['step']:z for z in a},'new':{z['step']:z for z in b}}
        past=set()
        with path.open(encoding='utf8') as f:
            for i,line in enumerate(f):
                commit,t,changes=json.loads(line)
                for mode in task:
                    record=by_step[mode].get(i)
                    if not record:
                        continue
                    n=task[mode]
                    clk=perf_counter()
                    out=engine.suggest(record['seed'])
                    latency[mode].append(1000*(perf_counter()-clk))
                    assert out.method==mode and record['commit']==commit and out.candidates==record['n']
                    ranks,logits=check[mode]
                    assert len(out.suggestions)==3
                    for k,item in enumerate(out.suggestions):
                        assert item.item==record['order'][int(ranks[n,k])]
                        assert abs(item.score-1./(1.+np.exp(-float(logits[n,k]))))<1e-6
                        assert set(item.direct_uses)<=past and all(q in past for _,q in item.nearby_uses)
                        direct+=int(bool(item.direct_uses))
                        near+=int(bool(item.nearby_uses))
                    task[mode]+=1
                clk=perf_counter()
                assert engine.observe(commit,day=t//86400,paths=[p for op,p in changes if op!='D'],
                                      deleted=[p for op,p in changes if op=='D'])
                latency['write'].append(1000*(perf_counter()-clk))
                past.add(commit)
        stamp[repo]=dict(n=len(past),seen=len(by_step['seen']),new=len(by_step['new']))
        print(repo,task,round(perf_counter()-start,1),flush=True)
    assert all(task[m]==len(check[m][0]) for m in task)
    target=OUT/'deployed.json'
    stats={k:dict(p50_p95_ms=np.percentile(v,[50,95]).tolist(),seconds=sum(v)/1000) for k,v in latency.items()}
    if target.exists():
        stats=read(target)['timings']
    receipt(target,dict(done=now(),seconds=perf_counter()-start,script=sha(Path(__file__)),timings=stats,
         projects=stamp,verified=task,exact_choices=True,absolute_tolerance=1e-6,direct=direct,nearby=near,
         model=DIGEST,api_cny=0,model_tokens=0))


if __name__=='__main__':
    assert __debug__
    run()
