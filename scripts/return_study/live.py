"""Replay the deployment path against every test prediction, including censored ends."""
from pathlib import Path
from itertools import groupby
import json
from time import perf_counter
import numpy as np
from associative_memory import activity_router as ar, session_recall as sr
from .paths import RUN, receipt, read, sha, now
from .prepare import path_for
from .audit import LOCK


def verify():
    begin = perf_counter()
    report = read(RUN/'test.done.json')
    assert report['lock']==LOCK and report['output']==sha(RUN/'test.forecast.npz')
    x = np.load(RUN/'test.forecast.npz')
    expected,prob,known = x['choices'],x['peaks'],x['known']
    closes = RUN/'test.receipts.jsonl'
    assert sha(closes)==read(RUN/'receipts.json')['groups']['test']['sha256']
    details = {}
    for feed in (True,False):
        model = ar.ActivityRouter(completion_feed=feed)
        index = report['methods'].index(model.method)
        n = 0
        latencies = []
        t = perf_counter()
        with path_for('test').open(encoding='utf8') as inp, closes.open() as tape:
            for line,times in zip(inp,tape,strict=True):
                rows = sorted(zip(json.loads(line)['history'],json.loads(times),strict=True),key=lambda e:e[0][0])
                history = []
                tracker = sr.SessionRecall()
                for tick,source in groupby(rows,key=lambda e:e[0][0]):
                    batch = list(source)
                    roster,_ = tracker.visible(tick)
                    if len(roster)>1:
                        for (_,_,task,channel,tokens),_ in batch:
                            # Supply only the acknowledgements present in the snapshot.
                            views = [(v,end if feed and end is not None and end<tick else None)
                                     for v,end in history[-128:]]
                            clk = perf_counter()
                            result = model.forecast(views,tick,channel,tokens)
                            latencies.append(1000*(perf_counter()-clk))
                            assert result.ranking[0][0]==roster[expected[n,index]], n
                            assert np.float32(result.ranking[0][1])==prob[n,index],n
                            assert np.float32(result.known)==known[n,index],n
                            n += 1
                    for (_,_,task,channel,tokens),end in batch:
                        visit = sr.Visit(tick,task,channel,tuple(tokens))
                        tracker.observe(visit)
                        history.append((visit,end))
        assert n==report['n']
        details[model.method] = dict(n=n,seconds=perf_counter()-t,p50_p95_ms=np.percentile(latencies,[50,95]).tolist())
        print(model.method,details[model.method],flush=True)
    out = RUN/'live.json'
    if out.exists():
        details = read(out)['details']
    receipt(out,dict(done=now(),seconds=perf_counter()-begin,details=details,config=ar.DIGEST,
            script=sha(Path(__file__)),router=sha(Path(ar.__file__)),lock=LOCK))


if __name__ == '__main__':
    assert __debug__
    verify()
