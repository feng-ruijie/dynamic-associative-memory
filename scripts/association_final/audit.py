"""Post-run diagnosis of the top-three boundary; no model or feedback updates."""
from __future__ import annotations
from collections import Counter
import gzip,json,math
from pathlib import Path
from time import perf_counter

from .trial import CFG,WORK,validate,LAYERS,point,N
from .summarize import export
from scripts.v1_study.common import ROOT,files,read,sha,receipt,now


def run():
    started=perf_counter()
    validate()
    src=WORK/"probes.jsonl.gz"
    result=read(WORK/"results.json")
    assert result["execution"]["sources"][src.relative_to(ROOT).as_posix()]==sha(src)
    totals={k:Counter() for k in ("all",*LAYERS)}
    rows=[]
    summaries=[]
    with gzip.open(src,"rt",encoding="utf8") as r:
        for line in r:
            data=json.loads(line)
            if data["type"]!="case":
                continue
            case=data["case"]
            cue,b=case["cue"],case["target"]
            base=data["static"]
            old=point(base,b)
            other=[x for x in base["ranked"] if x["memory_id"]!=b]
            threshold=other[CFG.max_selected_nodes-1]["score"]
            margin=threshold-old["score"]
            assert all(cue in z["selected"] for z in data["points"])
            for sample in data["points"]:
                assert other==[x for x in sample["reading"]["ranked"] if x["memory_id"]!=b]
                assert abs(margin-sample["bonus"])>1e-10
                assert (margin<sample["bonus"])==sample["hit"]
            top=data["points"][-1]
            assert base["seeds"]==[cue]
            seed,=(q for q in base["ranked"] if q["memory_id"]==cue)
            assert math.isclose(seed["semantic_score"],1.,abs_tol=1.e-10)
            ceiling=CFG.beta_usage*seed["semantic_score"]
            assert abs(ceiling-margin)>1e-10
            category=("already" if old["hit"] else "crossed" if top["hit"]
                    else "out_of_reach" if margin>ceiling else "within_ceiling")
            k=next((p["dose"] for p in data["points"] if p["hit"]),"")
            for group in ("all",case["layer"]):
                totals[group].update([category])
                totals[group].update(n=1,up=int(top["rank"]<old["rank"]),missed_after_rise=int(
                                    top["rank"]<old["rank"] and not top["hit"]))
            rows.append(dict(**case,old_rank=old["rank"],final_rank=top["rank"],first_top3=k,
                static=old["score"],third_other=threshold,gap=margin,max_bonus=ceiling,
                observed_bonus=top["bonus"],category=category))
            if "switch" in data:
                timeline=data["switch"]["steps"]
                assert all(n["choices"]["v1"]==("new" if n["new_share"]>.5 else "old") for n in timeline)
                assert all(n["choices"]["v1"]==n["choices"]["decay"] for n in timeline)
                assert all(n["choices"]["count"]==("old" if n["step"]<N else "new") for n in timeline if n["step"]!=N)
                summaries.append(dict(id=case["id"],first_preferred=next(
                    (r["step"] for r in timeline if r["prioritized"]),""),
                    new_at_end=timeline[-1]["prioritized"],new_top3_at_end=timeline[-1]["new"]["hit"]))
    assert len(rows)==600 and len(summaries)==200
    export("threshold.csv",rows)
    export("priority.csv",summaries)
    receipt(WORK/"threshold.json",dict(status="complete",done=now(),seconds=perf_counter()-started,
        check=totals,source=files([Path(__file__),src,WORK/"threshold.csv",WORK/"priority.csv"]),
        calls=0,input_tokens=0,output_tokens=0,api_cny=0,
        limits="Post-hoc calculation at fixed candidate and seed sets. Compare the target score to the "
               "third-highest score among the other ten. Even a full edge cannot add more than beta_usage "
               "times the cue score. A ceiling is not a forecast of real performance."))
    print(totals)


if __name__=="__main__":
    assert __debug__
    run()
