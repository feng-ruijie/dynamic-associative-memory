"""Offline re-tabulation of archived evidence. Never generate a new answer or modify a submitted plan."""
from __future__ import annotations
from collections import Counter,defaultdict
import json,math,sys
from pathlib import Path
from time import perf_counter
from statistics import mean
import numpy as np

from scripts.v1_study.common import ROOT,read,sha,receipt,save,files,now
from .trial import WORK
from .ledger import get

BASE=ROOT/"runs"


def jsonl(p):
    return list(map(json.loads,p.read_bytes().splitlines()))


def actors():
    root=BASE/"agent-session-return-20261215"
    labels=read(root/"hold.evaluation.json")
    dev=read(root/"dev.evaluation.json")
    for field in ("user","repo"):
        assert not {x[field] for x in labels}&{x[field] for x in dev}
    assert "all predictions identical" in (WORK/"agentlogs-verify.log").read_text("utf8")
    taken=np.load(root/"predictions.npy",allow_pickle=False)
    names=read(root/"done.json")["agents"]
    assert len(taken)==len(labels)==42186 and taken.shape[1]==len(names)
    right=Counter()
    units=set()
    for r,v in zip(labels,taken,strict=True):
        assert 0<=r["answer"]<r["choices"] and v.min()>=0 and v.max()<r["choices"]
        if not r["terminal"]:
            continue
        units.add((r["user"],r["repo"]))
        for k,x in zip(names,v,strict=True):
            right[k]+=int(r["answer"]==x)
    assert len(units)==3844==sum(r["terminal"] for r in labels)
    assert all(get(34)["results"]["last_per_workspace"]["methods"][k]["correct"]==v for k,v in right.items())
    extra=BASE/"adaptive-association-20261215"
    terms=read(extra/"reserve/hold.evaluation.json")
    other=np.load(extra/"reserve.npy",allow_pickle=False)
    heads=read(extra/"reserve.receipt.json")["methods"]
    assert len(terms)==len(other)==5511 and len(heads)==other.shape[1]
    assert units.isdisjoint({(r["user"],r["repo"]) for r in terms})
    items={k:int(np.sum(other[:,i]==np.array([r["answer"] for r in terms]))) for i,k in enumerate(heads)}
    assert all(get(33)["results"]["reserve"]["groups"]["rolling"]["methods"][k]["hits"]==v for k,v in items.items())
    shared=len(set(r["user"] for r in terms)&set(r["user"] for r in labels))
    return dict(rolling=len(labels),terminal=len(units),terminal_correct=right,
                other_reserve=len(terms),reserve_hits=items,shared_actors=shared)


def workflows():
    from scripts.workflow_trial import evaluate
    x,p,_=evaluate.audit()
    root=evaluate.RUN
    truth={r["id"]:r for r in read(root/"hold.targets.json")}
    dev=read(root/"dev.targets.json")
    for feature in ("session","source"):
        assert not {r[feature] for r in dev}&{r[feature] for r in truth.values()}
    results=Counter()
    for case,out in zip(x,p,strict=True):
        assert case["id"]==out["id"]
        label=truth[case["id"]]["actual"]
        assert label in case["tools"]
        for a,t in out["top"].items():
            results[a]+=int(t==label)
    assert len(truth)==len(x)==455
    assert all(get(42)["evaluation"]["methods"][k]["correct"]==v for k,v in results.items())
    return dict(n=len(x),sessions=len({r["session"] for r in truth.values()}),correct=results)


def trace():
    from scripts.trace_holdout import report
    assert "Verified" in (WORK/"trace-verify.log").read_text("utf8")
    rows,cost=report.audit()
    data=report.metrics(rows)
    archived=get(40)
    assert data["n"]==121 and data["clusters"]==79
    aligned=0
    for arm,v in data["arms"].items():
        for mode in ("official","strict"):
            a,b=v[mode],archived["pooled"]["arms"][arm][mode]
            assert a["correct"]==b["correct"] and a["invalid"]==b["invalid"]
            assert np.allclose(a["paired_minus_arm"]["cluster95"],b["paired_minus_arm"]["cluster95"])
        aligned+=v["truncated"]
    seen=sum(r["train_count"]>0 for r in rows)
    assert seen==archived["seen"]["n"]
    return dict(n=len(rows),overlap_by_body=seen,clusters=data["clusters"],truncated_arm_rows=aligned,
                hit={k:[r[z]["correct"] for z in ("official","strict")] for k,r in data["arms"].items()})


def conflict():
    d=BASE/"scnet-lightmem-4b-120-cached"
    prev=read(d/"replay-check.json")
    assert len(prev)==32 and all(r["exact_ranked_contents"] for r in prev)
    keys={tuple(v) for v in read(d/"cohort.json")["case_keys"]}
    review={tuple(r["case"]):r for r in read(d/"question-review.json")}
    judges={tuple(z["key"]):z for z in jsonl(d/"judge/judgments.jsonl")}
    assert len(judges)==len(review)==len(keys)==120
    found=set()
    counts=defaultdict(list)
    for p in jsonl(d/"predictions.jsonl"):
        for s in p["Full_Session_Chain"]:
            for q in s["Session_Questions"]:
                k=(p["Persona_Index"],s["Session_ID"],q["question_id"])
                assert k not in found
                found.add(k)
                row=review[k]
                j=judges[(p["ID"],*k[1:])]
                assert row["question"]==q["question"] and row["reference"]==q["answer"]
                assert j["method"]=="llm_judge" and row["answer"]==q["Model_Answer"]==j["answer"]
                assert row["reader_shown"]==q["Retrieved_Memories"][:3]
                assert row["kind"]==q["conflict_type"]==j["conflict_type"]
                aa=j["black_box"][row["kind"].split("_")[0]+"_answer_accuracy"]
                assert aa==row["AA"] and aa in (0,.5,1)
                counts[row["kind"]].append(aa)
    assert found==keys and len(counts)==3 and all(len(v)==40 for v in counts.values())
    dist={k:mean(v) for k,v in counts.items()}
    assert dist==get(57)["all"]["by_type"] and mean(dist.values())==get(57)["all"]["three_type_macro"]
    return dict(per_type=dist,macro=mean(dist.values()),n=len(found),partial=sum(v.count(.5) for v in counts.values()),
                human_verified=get(57)["human_verified"],replayed=len(prev))


def chinese():
    d=BASE/"usage-bf16-20261212"
    groups=defaultdict(dict)
    for r in read(d/"scored.json"):
        key=(r["scenario"],r["question"],r["history"],r["order"],r["arm"])
        hit=len(set(r["sources"])&set(r["gold"]))
        assert hit==r["hits"] and len(r["gold"])==3
        assert r["budget"] not in groups[key]
        groups[key][r["budget"]]=(hit,r["context"])
    scores=defaultdict(list)
    for k,v in groups.items():
        assert v[128]==v[512]
        scores[k[-1]].append(v[128][0]/3)
    ref=get(67)["tables"]["balanced"]
    assert len(groups)==1296 and all(len(z)==216 for z in scores.values())
    assert all(math.isclose(100*mean(v),ref[k]["recall_pct"]) for k,v in scores.items())
    return dict(groups=len(groups),repeated_budgets_identical=True,summary={k:100*mean(v) for k,v in scores.items()})


def new_files():
    from scripts.v1_study.public_data import REPOS,collect,SOURCE
    from scripts.v1_study.public_build import load_cases
    from scripts.v1_study.public_score import validate,paired
    from itertools import groupby
    ranks,_,methods=validate("new")
    result=[]
    offset=0
    for project,part in groupby(load_cases("new"),key=lambda r:r["repo"]):
        series=jsonl(SOURCE/(collect.slug(project)+".jsonl"))
        appeared=set()
        j=0
        for r in part:
            while j<r["step"]:
                appeared.update(f for op,f in series[j][2] if op!="D")
                j+=1
            hits={k:int(bool(set(r["eligible"])&{r["order"][z] for z in ranks[offset,methods.index(k)]}))
                  for k in ("static","transfer")}
            result.append(dict(repo=project,step=j,reappeared=r["seed"] in appeared,
                               eligible=bool(r["eligible"]),**hits))
            offset+=1
    assert offset==6938
    save(WORK/"new-file-check.json",result)
    m=[x for x in result if x["eligible"] and not x["reappeared"]]
    paired_delta=paired(np.array([r["repo"] for r in m]),np.array([100*(r["transfer"]-r["static"]) for r in m]))
    assert set(r["repo"] for r in m)==set(REPOS)
    value={k:100*mean(mean(x[k] for x in m if x["repo"]==p) for p in REPOS) for k in ("static","transfer")}
    return dict(n=offset,reappeared=sum(x["reappeared"] for x in result),
        reappeared_eligible=sum(x["reappeared"] and x["eligible"] for x in result),retained=len(m),
        macro=value,paired_delta=paired_delta,
        scope="Post hoc: exclude names that were already present in earlier retained nondeletion changes. "
              "Does not prove first use before the start of this history.")


if __name__=="__main__":
    assert __debug__
    actions={"actors":actors,"workflows":workflows,"trace":trace,"conflict":conflict,"chinese":chinese,"new_files":new_files}
    for name in (sys.argv[1:] or actions):
        start=perf_counter()
        r=actions[name]()
        receipt(WORK/(name+".json"),dict(done=now(),seconds=perf_counter()-start,result=r,code=sha(Path(__file__)),
             api_cny=0,gen_input_tokens=0,gen_output_tokens=0))
        print(name,str(r)[:350],flush=True)
