"""Recompute target ranks and transitions from the immutable per-query readings."""
from __future__ import annotations
import csv,gzip,json,math,sys
from collections import Counter,defaultdict
from time import perf_counter
from statistics import fmean
import numpy as np

from .trial import WORK,SEED,LAYERS,N,HORIZON,CFG,PLANS,validate,point,blocks
from scripts.v1_study.common import read,files,sha,now,receipt,save

def export(name,rows):
    path=WORK/name
    if path.exists():
        with path.open(encoding="utf-8-sig",newline="") as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows],name
    else:
        with path.open("x",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def by_project(rows,which):
    samples=defaultdict(list)
    for r in rows:
        samples[r["cluster"]].append(which(r))
    assert len(samples)==50 and len(set(map(len,samples.values())))==1
    return np.array([fmean(samples[k]) for k in sorted(samples)])


def size(rows,idx):
    avg=lambda col:fmean(r[col] for r in rows)
    d=by_project(rows,lambda r:r["dynamic_hit"]-r["static_hit"])
    cut=np.percentile(100*d[idx].mean(axis=1),[2.5,97.5])
    wins=sum(r["dynamic_hit"]>r["static_hit"] for r in rows)
    losses=sum(r["dynamic_hit"]<r["static_hit"] for r in rows)
    assert losses==0
    return dict(n=len(rows),static_hits=sum(r["static_hit"] for r in rows),dynamic_hits=sum(r["dynamic_hit"] for r in rows),
                static_pct=100*avg("static_hit"),dynamic_pct=100*avg("dynamic_hit"),
                opposite_hits=sum(r["opposite_hit"] for r in rows),opposite_pct=100*avg("opposite_hit"),
                mean_weight=avg("weight"),mean_bonus=avg("bonus"),static_rank=avg("static_rank"),
                dynamic_rank=avg("dynamic_rank"),gain_pp=100*float(d.mean()),lo95=float(cut[0]),hi95=float(cut[1]),
                wins=wins,losses=losses,projects_up=int((d>0).sum()),improved_rank=sum(r["dynamic_rank"]<r["static_rank"] for r in rows))


def flatten(raw):
    catalog={}
    points=[]
    reversal=[]
    check=0
    for record in raw:
        if record["type"]=="catalog":
            c=record["catalog"]
            catalog[c["cluster"]]=c
            continue
        case=record["case"]
        a,b,c=case["cue"],case["target"],case["alternate"]
        query=catalog[case["cluster"]]["text"][a]
        prior=point(record["static"],b)
        for z in record["points"]:
            k=z["dose"]
            ev=blocks(record["order"],k,a,b)
            assert ev==z["events"] and sum(len(v)==2 for v in ev)==k
            assert Counter(x for s in ev for x in s)=={a:N,b:N}
            new=point(z["reading"],b)
            assert z["reading"]["query"]==query==record["static"]["query"]
            assert z["reading"]["pre_step"]==2*N and new["hit"]==z["hit"]
            assert math.isclose(new["score"]-prior["score"],z["bonus"],abs_tol=1.e-12)
            w=0.
            for pair in ev:
                w=min(1.,w*.98+.1*int(len(pair)==2))
            assert abs(w-z["weight"])<1.e-10
            if k==N:
                control=z["control"]["result"]
                neg=record["unrelated_static"]
                assert neg["ranked"]==control["ranked"] and control["seeds"]==[case["unrelated"]]
                check+=1
            points.append(dict(**case,query=query,k=k,weight=w,bonus=z["bonus"],static_score=prior["score"],
                dynamic_score=new["score"],static_rank=prior["rank"],dynamic_rank=new["rank"],
                static_hit=prior["hit"],dynamic_hit=new["hit"],other_hit=point(z["reading"],c)["hit"]))
        if "switch" in record:
            for z in record["switch"]["steps"]:
                j=z["step"]
                assert z["reading"]["query"]==query
                assert abs(z["old_w"]-.1*sum(.98**i for i in range(N))*.98**j)<1.e-10
                assert abs(z["new_w"]-min(1.,.1*sum(.98**i for i in range(j))))<1.e-10
                assert z["choices"]["v1"]==z["choices"]["decay"]
                reversal.append(dict(**case,query=query,step=j,old_weight=z["old_w"],new_weight=z["new_w"],
                    old_score=z["old"]["score"],new_score=z["new"]["score"],
                    old_top3=z["old"]["hit"],new_top3=z["new"]["hit"],new_outranks_old=z["prioritized"],
                    static_prefers_new=int(point(record["static"],c)["rank"]<prior["rank"]),
                    v1_new_share=z["new_share"],v1_old_share=1.-z["new_share"],count_share=z["count_share"],
                    strict_count=z["strict_count"],**z["choices"]))
    assert len(catalog)==50 and len(points)==600*(N+1) and len(reversal)==200*(HORIZON+1) and check==600
    indexes={(r["cluster"],r["cue"],r["target"],r["k"]):r for r in points}
    assert len(indexes)==len(points)
    for r in points:
        mirror=indexes[r["cluster"],r["cue"],r["alternate"],r["k"]]
        r["opposite_hit"]=mirror["other_hit"]
    return points,reversal,check


def run():
    t=perf_counter()
    validate()
    info=read(WORK/"complete.json")
    from scripts.v1_study.common import ROOT
    assert all(sha(ROOT/k)==v for k,v in info["sources"].items())
    with gzip.open(WORK/"probes.jsonl.gz","rt",encoding="utf8") as f:
        points,rev,check=flatten(json.loads(line) for line in f)
    idx=np.random.default_rng(SEED).integers(0,50,(10000,50))
    total=[]
    for group in ("all",*LAYERS):
        for k in range(N+1):
            rows=[r for r in points if (group=="all" or group==r["layer"]) and k==r["k"]]
            total.append(dict(layer=group,k=k,**size(rows,idx)))
    transition=[]
    for j in range(HORIZON+1):
        group=[r for r in rev if r["step"]==j]
        assert len(group)==200
        d={k:fmean(r[k] for r in group) for k in ("old_weight","new_weight","v1_old_share","v1_new_share","count_share")}
        d.update({k:sum(r[k] for r in group) for k in ("old_top3","new_top3","new_outranks_old","static_prefers_new","strict_count")})
        assert d["static_prefers_new"]==100
        for m in PLANS:
            d[m+"_new"]=sum(r[m]=="new" for r in group)
            d[m+"_ask"]=sum(r[m]=="ask" for r in group)
        transition.append(dict(step=j,n=len(group),**d))
    milestones={}
    for signal in ("v1_new","strict_count","new_outranks_old","path_adaptive_new"):
        milestones[signal]=dict(first_majority=next((r["step"] for r in transition if r[signal]>100),None),
               first_all=next((r["step"] for r in transition if r[signal]==200),None))
    milestones["edge_weight_cross"]=next(r["step"] for r in transition if r["new_weight"]>r["old_weight"])
    for name,rows in [("dose.csv",total),("pairs.csv",points),("switch.csv",transition),("switch-trace.csv",rev)]:
        export(name,rows)
    report=dict(done=now(),seconds=perf_counter()-t,counts=info["n"],execution=info,dose=total,
                switch=transition,milestones=milestones,negative_unchanged=check,
                verification=files([WORK/name for name in ("pairs.csv","dose.csv","switch.csv","switch-trace.csv","complete.json")]))
    receipt(WORK/"results.json",report)
    print("dose",[(v["k"],v["static_hits"],v["dynamic_hits"],v["opposite_hits"],round(v["dynamic_rank"],2)) for v in total if v["layer"]=="all"])
    print("switch",milestones)
    print("cross",[(r["step"],r["new_outranks_old"],r["v1_new"],r["count_new"]) for r in transition])


if __name__=="__main__":
    assert __debug__
    run()
