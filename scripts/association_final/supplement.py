"""Audit the useful engineering and benchmark contrasts at their actual, limited endpoints."""
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter
import ast,csv,math
from .trial import ROOT,WORK,RUN,read,sha,files,now
from scripts.v1_study.common import receipt
from .ledger import get

BASE=ROOT/"runs"


def run():
    t=perf_counter()
    checks={}
    origin=[]
    def rows(s):
        p=BASE/s
        origin.append(p)
        return read(p)
    m=rows("agent-memory-v1-20261215/intent-regression/scores.json")
    assert len({r["id"] for r in m})==768
    for name in ("earlier","json"):
        c=Counter()
        for r in m:
            v=r["arms"][name]
            c.update(intent=int(v["intent_correct"]),plan=int(v["exact"]))
        ref=get(6)["regression"][name]
        assert (c["intent"],c["plan"])==(ref["correct"],ref["exact"])
        checks["intent/"+name]=c
    points=rows("association-scope-20261215/replay/scored.json")
    assert len(points)==432 and all(len(p["truth"])==4 for p in points)
    for method in ("single_read","joint_read","full_codes_strict","single_codes_strict"):
        score=sum(a==b for e in points for a,b in zip(e["truth"],e["choices"][method],strict=True))
        assert score==get(15)["results"]["report"]["groups"]["all"]["stats"][method]["correct"]
        checks["scope/"+method]=score
    bundle=rows("return-bundle-20261215/operator/scored.json")
    assert len({r["key"] for r in bundle})==768
    for name in ("joint","local"):
        for metric in ("retrieved","plan"):
            n=sum(z["results"][name][metric] for z in bundle)
            assert n==get(25)["report"]["results"]["all"]["methods"][name][metric]
            checks["bundle/"+name+"/"+metric]=n
    full=rows("return-bundle-20261215/path/scored.json")
    matched=rows("return-bundle-20261215/path-matched/scored.json")
    ranks=rows("return-bundle-20261215/path-matched/paths.json")
    assert len(full)==len(matched)==len(ranks)==384
    for u,v,r in zip(full,matched,ranks,strict=True):
        assert u["key"]==v["key"]==r["key"] and u["metrics"]["adaptive"]["plan"]==v["adaptive"]
        assert not v["same_input"] or v["same_answer"]
    for method in ("adaptive_daily","decay_daily"):
        n=sum(row["chosen"][method]==[old["ids"][k] for k in ("script","source","settings")]
                       for row,old in zip(ranks,full,strict=True))
        assert n==get(21)["retrieval"]["results"]["all"]["correct"][method]
        checks["three/"+method]=n
    path=BASE/"locomo-cocitation-4b-20261213/review.csv"
    origin.append(path)
    with path.open(encoding="utf-8-sig") as f:
        review=list(csv.DictReader(f))
    for m in ("bare","combined"):
        subset=[r for r in review if r["arm"]==m]
        assert len({(z["ns"],z["index"]) for z in subset})==len(subset)==96
        good=[]
        for z in subset:
            if z["valid"]=="True":
                gold=set(ast.literal_eval(z["gold"]))
                found=set(ast.literal_eval(z["sources"]))
                good.append(len(gold&found)/len(gold))
                assert math.isclose(good[-1],float(z["recall"]))
        assert len(good)==91
        f1=100*mean(float(r["f1"]) for r in subset)
        for k,z in [("f1",f1),("recall",100*mean(good))]:
            assert math.isclose(get(55)["test"][m][k],z,abs_tol=1e-8)
            checks["cocite/"+m+"/"+k]=z
    for name,attr in get(54)["protocol"]["cohort"].items():
        plan=rows("locomo-deepseek-96-20261212/lightmem/"+name+"-plan.json")
        total=0
        for g in plan["groups"]:
            conv=g["conversion"]
            n=len(conv["timestamps_list"])//2
            assert sorted(i for lst in conv["valid_source_ids"] for i in lst)==list(range(n))
            total+=n
        assert total==attr["turns"]==plan["turns"]
        checks["day_coverage/"+name]=total
    result=dict(done=now(),seconds=perf_counter()-t,results=checks,api_cny=0,input_tokens=0,output_tokens=0,
                 checksums=files([*origin,Path(__file__)]))
    receipt(WORK/"supplement.json",result)
    print(checks)


if __name__=="__main__":
    assert __debug__
    run()
