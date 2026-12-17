"""Counterfactual intervention traces, distinct from benchmark accuracy.

Use a symmetric two-task construction. A request and all task fields stay constant.
The independent variables are prior support days, number of clicks per day, days
since the last observation, and the count of independent days supporting a switch.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import perf_counter

from associative_memory.v1 import AgentMemory, Request
from .common import RUN, CORE, DAY, read, save, now, receipt, sha, files
from .freeze import verify

METHODS = ("v1","decay","count","no_shift","no_daily_cap","latest")
OUT = RUN / "behavior"
DAYS = (2,4,8,16,32)
REPEATS = (1,12,32)
GAPS = (1,7,14,30,60,90,180,365)


def simulate(old,new,period,repeats):
    events = []
    def push(day,task,kind="choice",**attributes):
        fields = dict(view="tools",context="suite",accepted=True) if kind=="choice" else {}
        events.append(dict(project="demo",id=f"e{len(events)}",time=day*DAY+len(events),
                           task=task,kind=kind,**{**fields,**attributes}))
    for task in ("a","b"):
        push(0,task,"register",config={},tool="eval")
    for day in range(1,period+1):
        push(day,old)
    first = period + 1
    for _ in range(32):
        push(first,new,accepted=False)
    for _ in range(32):
        push(first + 1,new,once=True)
    for _ in range(repeats):
        push(first + 2,new)
    for i in range(1,10):
        push(first + 2 + i,new)
    checkpoints = {}
    def predict(m, day):
        q = Request("demo",day*DAY+3600000,"",view="tools",context="suite",intent="repeat")
        predictions = m.compare(q,policies=METHODS)
        return {k:dict(pick=("old" if p.task==old else "new" if p.task==new else "ask"),
                scores=dict(p.ranking),reason=p.reason,proof=p.evidence,signals=p.diagnostics)
                for k,p in predictions.items()}
    with AgentMemory(":memory:","test") as m:
        m.record_batch(events)
        for day in range(period,first+12):
            checkpoints[str(day-period)] = predict(m,day)
    with AgentMemory(":memory:","test") as m:
        m.record_batch(events[:period+2])
        gaps = {str(g):predict(m,period+g) for g in GAPS}
        assert all(v==checkpoints["0"] for v in gaps.values())
    assert checkpoints["0"]==checkpoints["1"]==checkpoints["2"]
    series = {k:[checkpoints[str(n)][k]["pick"] for n in [0,*range(3,13)]] for k in METHODS}
    return dict(old=old,new=new,prior=period,repeats=repeats,events=events,
                checks=checkpoints,gaps=gaps,series=series)


def run():
    start = perf_counter()
    verify()
    setup = dict(code=files([Path(__file__),*CORE.glob("*.py")]),methods=METHODS,
                 earlier_days=DAYS,first_day_multiplicity=REPEATS,days_without_obs=GAPS,
                 ask="Typed repeat, constant local view and context, empty text. No directives or role links.",
                 types=["original","32 rejected suggestions","32 once-only acceptances",
                        "one accepted day with 1/12/32 observations","nine further independent days"],
                 limitations="Mechanism check only. No latent human preference or success target assumed. "
                             "No model, embedding service or gold question. The lexical backend remains active.")
    save(OUT/"design.json",setup)
    runs = [simulate(a,b,n,r) for a,b in [("a","b"),("b","a")] for n in DAYS for r in REPEATS]
    save(OUT/"raw.json",runs)
    family = {}
    for name in METHODS:
        records = {}
        for n in DAYS:
            traces = [row["series"][name] for row in runs if row["prior"]==n]
            observations = {}
            for n_clicks in REPEATS:
                examples = [row["series"][name] for row in runs if row["prior"]==n and row["repeats"]==n_clicks]
                assert len(examples)==2 and examples[0]==examples[1]
                vals = examples[0]
                observations[str(n_clicks)] = dict(first_new=next((i for i,t in enumerate(vals) if t=="new"),None),
                          stable_new=next((i for i in range(len(vals)) if set(vals[i:])=={"new"}),None),
                          trace=vals)
            records[str(n)] = dict(by_first_day=observations,invariant=all(t==traces[0] for t in traces))
        family[name]=records
    assert all(t["invariant"] for t in family["v1"].values())
    result = dict(done=now(),seconds=perf_counter()-start,cases=len(runs),methods=family,
                  calls=0,input_tokens=0,output_tokens=0,api_cny=0,
                  design=sha(OUT/"design.json"),raw=sha(OUT/"raw.json"),
                  unchanged_without_observations=True,unchanged_after_rejected_or_one_off=True)
    receipt(OUT/"report.json",result)
    for name,series in family.items():
        print(name,[record["by_first_day"]["1"]["stable_new"] for record in series.values()],
              [record["by_first_day"]["32"]["trace"][1] for record in series.values()])


if __name__ == "__main__":
    assert __debug__
    run()
