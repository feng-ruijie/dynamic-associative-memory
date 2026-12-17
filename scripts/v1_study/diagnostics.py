"""Descriptive checks after the registered study. Never change a response or decision."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import perf_counter
import csv
import math

from .common import RUN, ROOT, now, read, files, receipt, verify_reader, sha
from .measures import paired
from .freeze import verify


def run():
    t=perf_counter()
    verify()
    base=RUN/"matched"
    report=read(base/"report.json")
    assert sha(base/"details.json")==report["output"]
    raw,cost=verify_reader(base)
    rows=read(base/"details.json")
    sets=read(base/"options.json")
    main,other,control="v1_evidence","lightmem","semantic_evidence"
    arms=list(report["arms"])
    with (ROOT/"output/v1/picks.csv").open(encoding="utf-8-sig") as f:
        scored={r["query_id"]:r for r in csv.DictReader(f)}
    assert len(rows)==len(scored)==len(sets)==600
    sizes=Counter(len(z) for z in sets.values())
    assert all("Q" in z and sum(1 for v in z.values() if v["task"] is None)==1 for z in sets.values())
    chance=math.fsum(n/size for size,n in sizes.items())
    panels={}
    parts={"all":rows,"path":[r for r in rows if r["kind"]=="path"],
           "apart_from_path":[r for r in rows if r["kind"]!="path"],
           "ambiguous":[r for r in rows if r["kind"]=="uncertain"],
           "task_only":[r for r in rows if r["kind"] not in ("path","uncertain")]}
    for name,part in parts.items():
        a={arm:sum(r["scores"][arm]["exact_memory"] for r in part) for arm in arms}
        effects={b:paired(part,main,b,"exact_memory") for b in [control,other,"lightmem_covered"]}
        panels[name]=dict(n=len(part),hits=a,paired_v1_vs=effects)
    invalid=[]
    traces={}
    for arm in arms:
        counts=Counter(r[arm] for r in scored.values())
        reason=Counter()
        for r in rows:
            request=scored[r["id"]]
            predicted=request[arm]
            data=raw[r["decisions"][arm]["job"]]
            if r["scores"][arm]["invalid"]:
                assert predicted=="INVALID"
                invalid.append(dict(method=arm,query=r["id"],job=data["key"],finish=data["finish"],raw=data["output"]))
            assert (request["gold"]==predicted)==r["scores"][arm]["exact_memory"]
            assert (request["gold"]=="Q")==(r["kind"]=="uncertain")
            if predicted=="Q":
                reason["appropriate" if request["gold"]=="Q" else "unneeded"]+=1
        assert counts["Q"]==report["arms"][arm]["explicit_asks"]==sum(reason.values())
        traces[arm]=dict(choices=counts,clarification=reason)
    split=[line for line in (base/"read.log").read_text("utf8").splitlines() if "OOM without output" in line]
    native=read(RUN/"independent/native/summary.json")["panels"]
    coverage=read(base/"exposure-summary.json")["groups"]
    clocks=read(RUN/"costs.json")
    ratios={}
    for method in ("lightmem","lightmem_covered","semantic_evidence"):
        ratios[method]=dict(
            total_token_saving=1-clocks["logical_600"][main]["total"]["total_tokens"]/clocks["logical_600"][method]["total"]["total_tokens"],
            record_token_saving=1-coverage["all"][main]["tokens"]/coverage["all"][method]["tokens"])
    result=dict(done=now(),seconds=perf_counter()-t,status="complete",sample="All 600 independent probes, 50 paired project clusters",
           expected_uniform_correct=chance,expected_uniform_rate=chance/len(rows),n_options=sizes,
           panels=panels,choices=traces,native_correct_asks=native["kind/uncertain"]["methods"]["v1"]["correct"],
           token_savings_vs=ratios,invalid=invalid,splits=split,returned=len(raw),batches=cost["batches"],
           cap=cost["receipt"]["caps"],max_input=cost["max_input"],max_output=cost["max_output"],
           note="Exploratory comparisons. Uniform expectation includes deliberate clarification as an option. "
                "Paired family intervals outside registered primary comparison are descriptive. "
                "No content-specific retry. 4B replies and all original scores kept exactly as recorded.",
           input_tokens=0,output_tokens=0,api_cny=0,sources=files([Path(__file__),base/"report.json",
             base/"options.json",base/"raw.jsonl",base/"details.json",base/"read.log",ROOT/"output/v1/picks.csv",
             RUN/"costs.json",RUN/"independent/native/summary.json",base/"exposure-summary.json"]))
    receipt(base/"diagnostics.json",result)
    print("uniform",chance, "splits",len(split), "invalid",len(invalid))
    for name in ("path","apart_from_path"):
        print(name,panels[name]["paired_v1_vs"][control])
    print([(r["method"],r["raw"][:60]) for r in invalid])


if __name__=="__main__":
    assert __debug__
    run()
