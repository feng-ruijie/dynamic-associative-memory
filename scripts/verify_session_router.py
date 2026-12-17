"""Replay every held-out user request through the deployable model."""
from pathlib import Path
from time import perf_counter
from itertools import groupby
import json
import numpy as np

from associative_memory import session_router as router
from associative_memory import session_recall as sr
from scripts.session_return.corpus import RUN,ROOT,read,sha,now,save
from scripts.session_return.report import DEST


def main():
    start=perf_counter()
    prediction=np.load(RUN/'predictions.npy',allow_pickle=False)
    info=read(RUN/'done.json')
    assert info['predictions']==sha(RUN/'predictions.npy')
    assert sha(RUN/'hold.history.jsonl')==read(RUN/'split.json')['groups']['hold']['sha256']
    index=info['agents'].index('dynamic')
    actor_model=router.SessionRouter()
    assert actor_model.forest==read(RUN/'heads.json')['dynamic']['params']
    n=0
    terminal=0
    for line in (RUN/'hold.history.jsonl').open(encoding='utf8'):
        block=json.loads(line)
        history=sr.SessionRecall()
        members=0
        for tick,chunk in groupby(sorted(block['history'],key=lambda z:z[0]),key=lambda z:z[0]):
            group=list(chunk)
            roster,_=history.visible(tick)
            for _,offset,actual,channel,tokens in group:
                if offset and len(roster)>1 and actual in roster:
                    features=history.features(tick,channel,tokens)
                    ranking=actor_model.rank(features)
                    assert roster[prediction[n,index]]==ranking[0][0],(n,ranking)
                    n+=1
                    members+=1
            for _,_,task,channel,tokens in group:
                history.observe(sr.Visit(tick,task,channel,tuple(tokens)))
        terminal+=int(members>0)
    assert n==len(prediction) and terminal==read(DEST)['results']['last_per_workspace']['n']
    result=dict(status='complete inference parity on frozen inputs, not an additional task-outcome test',
        time=now(),rows=n,workspaces=terminal,seconds=perf_counter()-start,actual_tool_calls=0,
        gen_input=0,gen_output=0,api_yuan=0,source=sha(DEST),
        code={p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__).resolve(),Path(router.__file__),Path(sr.__file__)]},
        artifacts={router.POLICY.relative_to(ROOT).as_posix():sha(router.POLICY)})
    file=DEST.with_name('session-router-parity-20261215.json')
    if file.exists():
        for k in ('time','seconds'):
            result[k]=read(file)[k]
    save(file,result)
    print(n,terminal,result['seconds'],sha(file))


if __name__=='__main__':
    main()
