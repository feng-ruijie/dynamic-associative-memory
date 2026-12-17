"""Replay accepted changes one at a time across the two disjoint deployment cohorts."""
from itertools import groupby
from time import perf_counter
from pathlib import Path
import json,sys
import numpy as np
from associative_memory import companion_memory as app
from . import cold,peers
from .extension import MORE,SOURCE as EXTRA
from .collect import ROOT,slug,sha,read,now
from scripts.return_study.paths import receipt

PARITY = ROOT/'runs/companion-live-20261215'
PARITY.mkdir(exist_ok=True)


def run(mode):
    start=perf_counter()
    if mode=='new':
        folder=cold.OUT
        rows=cold.load('unseen')
        summary=read(folder/'done.json')
        source=cold.NOVEL
        fname='predicted.npz'
        slot=summary['methods'].index('transfer')
    else:
        assert mode=='seen'
        folder=MORE
        rows=peers.load('fresh')
        summary=read(folder/'done.json')
        source=EXTRA
        fname='out.npz'
        slot=summary['names'].index('sibling')
    assert sha(folder/fname)==summary['output']
    with np.load(folder/fname) as f:
        expected=f['choices'][:,slot]
        score=f['values' if mode=='new' else 'scores'][:,slot]
    n=offset=direct=near=0
    latency=[]
    for repo,group in groupby(rows,key=lambda z:z['repo']):
        agent = app.CompanionMemory()
        samples={row['step']:row for row in group}
        file=source/(slug(repo)+'.jsonl')
        assert sha(file)==read(file.with_suffix('.json'))['data']
        observed=set()
        with file.open(encoding='utf8') as stream:
            for step,line in enumerate(stream):
                commit,ts,changes=json.loads(line)
                if step in samples:
                    item=samples[step]
                    before=perf_counter()
                    result=agent.suggest(item['seed'])
                    latency.append(1000*(perf_counter()-before))
                    assert result.method==mode and result.candidates==len(item['order'])
                    assert len(result.suggestions)==3 and commit==item['commit']
                    for rank,got in enumerate(result.suggestions):
                        ix=int(expected[n,rank])
                        assert got.item==item['order'][ix],(mode,n,rank)
                        assert abs(got.score-app.rp.sigmoid(float(score[offset+ix])))<1e-6
                        assert all(key in observed for key in got.direct_uses)
                        assert all(key in observed for _,key in got.nearby_uses)
                        direct+=int(bool(got.direct_uses))
                        near+=int(bool(got.nearby_uses))
                    n+=1
                    offset+=len(item['order'])
                agent.observe(commit,day=ts//86400,paths=[p for k,p in changes if k!='D'],
                              deleted=[p for k,p in changes if k=='D'])
                observed.add(commit)
        print(mode,repo,n,round(perf_counter()-start,2),flush=True)
    assert len(rows)==n and offset==len(score)
    path=PARITY/(mode+'.json')
    timing = read(path)['ms'] if path.exists() else np.percentile(latency,[50,95,99]).tolist()
    receipt(path,dict(n=n,candidate_slots=offset,exact_rankings=True,scores_abs_lt=1e-6,direct_examples=direct,
          nearby_examples=near,ms=timing,ms_percentiles=[50,95,99],seconds=perf_counter()-start,
          done=now(),source=sha(folder/fname),script=sha(Path(__file__)),runtime=sha(Path(app.__file__)),
          config=app.DIGEST,api_cny=0,output_tokens=0,input_tokens=0))


if __name__=='__main__':
    assert __debug__
    run(sys.argv[1])
