"""Rebuild the 96 x 3 answer/receipt/grade join without calling an endpoint or changing prior reports."""
from pathlib import Path
from collections import Counter
from time import perf_counter
import json,math

from scripts.locomo_ds96 import report as ds
from scripts.v1_study.common import ROOT,read,files,now,sha,receipt,save
from .ledger import get
from .trial import WORK


def run():
    t=perf_counter()
    ref=get(54)
    base=ROOT/ref["run"]
    plan=read(base/"protocol.json")
    source=ROOT/"data/locomo/locomo10.json"
    assert sha(source)==plan["source_sha256"]
    costs,idx,replies,issues=ds.fees(base,plan)
    rows=ds.validate(base,plan,read(source),replies)
    scorer=ds.rescore(rows)
    assert len(rows)==288 and len(idx)==5858
    for k in ("units","calls","input_tokens","output_tokens","length_stops","empty"):
        assert costs["total"][k]==ref["costs"]["total"][k]
    goals={}
    per={}
    labels={}
    for arm in ds.METHODS:
        items=[z for z in rows if z["method"]==arm]
        assert len(items)==96 and Counter(r["category"] for r in items)=={k:24 for k in ds.TYPES}
        assert set((x["ns"],x["index"]) for x in items)=={(n,k) for n,a in plan["cohort"].items() for k in a["indices"]}
        goals[arm]=ds.stats(items)
        assert all(math.isclose(v,ref["scores"][arm]["overall"][k],abs_tol=1e-10) for k,v in goals[arm].items())
        for r in items:
            identity=(r["ns"],r["index"],r["candidate"])
            assert labels.setdefault(identity,r["semantic"])==r["semantic"]
            per.setdefault((r["ns"],r["index"]),{})[arm]=dict(label=r["semantic"],f1=r["locomo_f1"])
    assert len(per)==96 and len(labels)==264
    reference=read(base/"judge/graded.json")["rows"]
    assert all(json.loads(x["raw"])["label"]==x["label"] for x in reference)
    assert len({(x["question"],x["reference"],x["candidate"]) for x in reference})==264
    save(WORK/"flash-rows.json",[dict(ns=k[0],i=k[1],score=v) for k,v in sorted(per.items())])
    receipt(WORK/"flash.json",dict(done=now(),seconds=perf_counter()-t,graded=len(rows),unique_judgment_inputs=len(labels),
              receipts=len(idx),scores=goals,metadata_flags=len(issues),costs=costs["total"],
              actual_arms="fixed prior static project reader, LightMem, A-MEM; different native prompts and QA temperatures",
              scope="Original system comparison only, judge is also answer model. No feedback effect measured.",
              inputs=files([Path(__file__),Path(ds.__file__),scorer,source,base/"protocol.json",base/"judge/graded.json",
                      base/"judge/locked.json",base/"judge/rubric.json",WORK/"flash-rows.json"]),
              new_api=0,new_input=0,new_output=0))
    print({a:(v["correct"],v["locomo_f1"]) for a,v in goals.items()},len(issues))


if __name__=="__main__":
    assert __debug__
    run()
