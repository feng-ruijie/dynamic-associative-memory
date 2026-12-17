"""Replay a deployment path on field workspaces, hiding future feedback and receipt times."""
from pathlib import Path
from itertools import groupby
from random import Random
from time import perf_counter
import numpy as np
from associative_memory import trusted_activity as live, receipt_trust as trust, session_recall as sr
from .sample import RUN, read, sha, now, blocks
from .design import delivery, CONDITIONS
from scripts.return_study.paths import receipt


def replay():
    begin = perf_counter()
    router = live.TrustRouter()
    report = read(RUN/'results.json')
    assert sha(RUN/'decisions.npz')==report['output']
    idx = report['arms'].index('online')
    checks = {}
    with np.load(RUN/'decisions.npz') as archive:
        targets = {k:archive[k][:,idx] for k in CONDITIONS['field']}
    j = 0
    latencies = []
    for block in blocks('field'):
        user,repo = block['user'],block['repo']
        rng = Random(int(user+repo,16)+230114)
        # One deployment condition per workspace, assigned independent of outcomes.
        kind = CONDITIONS['field'][int(repo,16)%len(CONDITIONS['field'])]
        history = trust.TrustHistory()
        previous = []
        visits = sr.SessionRecall()
        stream = sorted(block['history'],key=lambda r:r[0])
        for tick,source in groupby(stream,key=lambda r:r[0]):
            batch = list(source)
            roster,_ = visits.visible(tick)
            feedback = []
            if len(roster)>1:
                visible = [(v,end if end is not None and end<tick else None) for v,end in previous[-128:]]
                for _,_,task,ch,tokens,_ in batch:
                    t = perf_counter()
                    forecast,decision,weight = router.forecast(visible,tick,ch,tokens,history)
                    latencies.append(1000*(perf_counter()-t))
                    choice,w,support,accepted = targets[kind][j]
                    assert forecast.ranking[0][0]==roster[int(choice)],(kind,j)
                    assert np.isclose(weight,w,atol=1.e-6) and np.isclose(forecast.support,support,atol=1.e-6),j
                    assert bool(forecast.pick())==bool(accepted),j
                    feedback.append(decision.outcome(task))
                    checks[kind]=checks.get(kind,0)+1
                    j+=1
            for outcome in feedback:
                history.update(outcome)
            for _,_,task,ch,tokens,end in batch:
                visit = sr.Visit(tick,task,ch,tuple(tokens))
                visits.observe(visit)
                previous.append((visit,delivery(end,kind,rng.random(),len(previous))))
    assert j==report['rows']
    file = RUN/'parity.json'
    latency = np.percentile(latencies,[50,95]).tolist()
    if file.exists():
        latency = read(file)['p50_p95_ms']
    receipt(file,dict(rows=j,regimes=checks,p50_p95_ms=latency,seconds=perf_counter()-begin,done=now(),
                 config=live.DIGEST,engine=sha(Path(live.__file__)),script=sha(Path(__file__))))
    print(j,checks,latency)


if __name__=='__main__':
    assert __debug__
    replay()
