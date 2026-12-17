"""Blind evidence construction and deterministic scoring of the new first responses."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import sys

from associative_memory.v1 import AgentMemory
from scripts.v1_study import native,embedding,recall,external,measures,diary
from scripts.v1_study.common import (RUN,ROOT,READER,read,save,receipt,sha,key,now,
                                     prepare_jobs,files,verify_reader)
from . import rebuild
from .ingest import OUT,ARMS,HERE,verify,DIARIES

READ=OUT/"read"
CONTROL=rebuild.TYPED
SOURCE=RUN/"matched"
CONTROL_KEYS={"typed_v1":"v1_evidence","lightmem":"lightmem","lightmem_covered":"lightmem_covered"}


def construct():
    start=perf_counter()
    verify()
    front,_=rebuild.assignments(CONTROL)
    profiles=read(rebuild.DENSE/"prefixes.json")
    assert sha(rebuild.DENSE/"prefixes.json")==read(OUT/"bank-summary.json")["output"]
    original=read(rebuild.OLD_DENSE/"prefixes.json")
    assert sha(rebuild.OLD_DENSE/"prefixes.json")==sha(RUN/"independent/prefixes.json")
    assert read(DIARIES)==[diary.display(c) for c in original]
    encoders={"diary_v1":embedding.load(rebuild.DENSE),"typed_v1":embedding.load(rebuild.OLD_DENSE)}
    prompt=read(SOURCE/"jobs.json")
    assert prompt["system"]==recall.SYSTEM
    previous={b["key"]:b["user"] for b in prompt["tasks"]}
    old={(e["key"],e["method"]):e["job"] for e in read(SOURCE/"evidence.json")}
    frozen_options=read(SOURCE/"options.json")
    light={k:read(RUN/v/"found.json") for k,v in (("lightmem","lightmem"),("lightmem_covered","lightmem-covered"))}
    assert all(len(v)==600 for v in light.values())
    jobs=[]
    mapping=[]
    packs=[]
    proposals=[]
    missing=[]
    timings=[]
    for a,c in zip(profiles,original,strict=True):
        assert a["queries"]==c["queries"] and c["id"]==a["id"] and c["lang"]==a["lang"]
        owner=c["id"]
        typed_history,_=native.read_history(c,front)
        for arm,hist,client in [("diary_v1",a["events"],a),("typed_v1",typed_history,c)]:
            build=perf_counter()
            with AgentMemory(":memory:",owner,similarity=encoders[arm]) as agent:
                assert agent.record_batch(hist)==len(hist)
                elapsed=perf_counter()-build
                before=perf_counter()
                for q in client["queries"]:
                    qid=q["id"]
                    req=native.parse_request(client,q,front)
                    proposal=agent.suggest(req)
                    proposals.append(dict(id=qid,case=owner,arm=arm,result=proposal.to_dict()))
                    snap=agent.snapshot(q["project"],before=q["time"])
                    available=[r for r in snap.by_id.values() if r["kind"] in ("choice","register","scope","resource","link")]
                    if not available or (q["task"] and q["task"] not in snap.visible):
                        # No repair, no typed fallback: ask the common reader on empty evidence.
                        selected=[]
                        missing.append(dict(id=qid,arm=arm,case=owner))
                    else:
                        selected=recall.scored_evidence(client,snap,q,encoders[arm])["v1_evidence"]
                    visible={item["id"] for item in hist if item["time"]<q["time"]}
                    assert all(x["id"] in visible for x in selected)
                    # Only public roster, option IDs and the client request are shared across readers.
                    sources={arm:selected}
                    if arm=="typed_v1":
                        for lm,found in light.items():
                            sources[lm]=recall.light_rows(found,q)
                    assert frozen_options[qid]==recall.options(c,q)
                    for name,records in sources.items():
                        packed=recall.pack(records,bounded=True)
                        assert packed["n"]<=12 and packed["evidence_tokens"]<=1536
                        text=recall.question(c,q,packed,frozen_options[qid])
                        reference=previous[old[qid,CONTROL_KEYS.get(name,"v1_evidence")]]
                        tail="\n候选 / Options\n"
                        assert text.split(tail)[-1]==reference.split(tail)[-1]
                        if name in light:
                            assert text==reference
                        job=key("diary-replay",name,qid)
                        jobs.append(dict(key=job,user=text))
                        mapping.append(dict(job=job,method=name,key=qid,case=owner))
                        packs.append(dict(job=job,method=name,key=qid,evidence=packed["ids"],tokens=packed["evidence_tokens"],
                               used=packed["n"],skipped=packed["skipped"],same_as_original=text==reference))
                timings.append(dict(case=owner,arm=arm,sqlite_seconds=elapsed,processing_seconds=perf_counter()-before))
    assert Counter(r["method"] for r in mapping)=={k:600 for k in ARMS}
    assert len(proposals)==1200 and len(jobs)==2400
    save(READ/"packing.json",packs)
    save(OUT/"native-plans.json",proposals)
    save(OUT/"no-evidence.json",missing)
    save(OUT/"index-times.json",timings)
    prepare_jobs(READ,recall.SYSTEM,jobs,mapping,908133,dict(source=sha(OUT/"policy.json"),
                 packing=sha(READ/"packing.json"),options=sha(SOURCE/"options.json"),
                 inputs=files([rebuild.DENSE/"prefixes.json",rebuild.OLD_DENSE/"prefixes.json",
                    rebuild.DENSE/"vectors.npz",rebuild.OLD_DENSE/"vectors.npz",CONTROL/"raw.jsonl",
                    OUT/"native-plans.json",OUT/"bank-summary.json",OUT/"no-evidence.json"]),
                 duration=perf_counter()-start,arms=ARMS,k=recall.K,budget=recall.BUDGET),
                 sources=(Path(__file__),HERE/"ingest.py",HERE/"rebuild.py"))
    print("missing",len(missing),"identical",Counter(x["method"] for x in packs if x["same_as_original"]))


def evaluate():
    start=perf_counter()
    verify()
    raw,cost=verify_reader(READ)
    cfg=read(READ/"setup.json")["protocol"]
    assert all(sha(ROOT/k)==v for k,v in cfg["inputs"].items())
    assert sha(READ/"packing.json")==cfg["packing"] and sha(SOURCE/"options.json")==cfg["options"]
    options=read(SOURCE/"options.json")
    index={(r["key"],r["method"]):r["job"] for r in read(READ/"evidence.json")}
    old={(r["key"],r["method"]):r["job"] for r in read(SOURCE/"evidence.json")}
    past,_=verify_reader(SOURCE)
    native_plans={(r["id"],r["arm"]):r["result"] for r in read(OUT/"native-plans.json")}
    orig_native={r["id"]:r["main"] for r in read(RUN/"independent/native/details.json")}
    prior={r["id"]:r for r in read(SOURCE/"details.json")}
    packing={r["job"]:r for r in read(READ/"packing.json")}
    assert len(raw)==len(index)==len(packing)==2400
    cases,labels=measures.records("independent")
    scores=[]
    totals={m:Counter() for m in ARMS}
    plans={m:Counter() for m in ("diary_v1","typed_v1")}
    for c,truth in zip(cases,labels,strict=True):
        assert c["id"]==truth["id"]
        for ref in truth["questions"]:
            qid=ref["id"]
            target=dict(task=ref["target"],materials=ref["materials"])
            gold,=[code for code,v in options[qid].items() if v==target]
            row=dict(id=qid,case=c["id"],language=c["lang"],world=truth["world"],kind=ref["kind"],
                    cluster=truth["cluster"],days=ref["days"],gold=gold,scores={},plans={},results={})
            for method in ARMS:
                job=index[qid,method]
                response=raw[job]
                item=packing[job]
                choice=external.answer(response,options[qid])
                correct=int(choice==target)
                invalid=choice is None
                is_ask=bool(choice is not None and choice["task"] is None)
                asked=int(is_ask and not correct)
                wrong=1-correct-asked
                m=dict(exact_memory=correct,invalid=int(invalid),wrong=wrong,extra=asked,asks=int(is_ask))
                row["scores"][method]=m
                row["results"][method]=dict(job=job,choice=choice,output=response["output"])
                count=totals[method]
                count.update(**m,n=1,caps=int(response["finish"]=="length"),
                            evidence_tokens=item["tokens"],inputs=response["input_tokens"],outputs=response["output_tokens"],
                            omitted=item["skipped"],same_prompt=int(item["same_as_original"]))
                if method in CONTROL_KEYS:
                    prior_method=CONTROL_KEYS[method]
                    earlier=past[old[qid,prior_method]]
                    count.update(same_ids=int(earlier["raw_ids"]==response["raw_ids"]),
                                 previous_hits=prior[qid]["scores"][prior_method]["exact_memory"])
                if method in plans:
                    p=native_plans[qid,method]
                    broken=p["intent"]["reason"] in ("unfinished","invalid") or p["reason"]=="invalid"
                    ok=not broken and measures.strict(measures.normalized_plan(p["plan"]),ref["plan"])
                    extra=not ok and not broken and p["plan"]["action"]=="clarify"
                    record=dict(correct=int(ok),wrong=int(not ok and not extra),extra=int(extra),
                               invalid=int(broken),exact_previous=int(measures.strict(p["plan"],orig_native[qid]["plan"])))
                    plans[method].update(n=1,**record)
                    row["plans"][method]=record
            scores.append(row)
    assert len(scores)==600
    save(OUT/"scored.json",scores)
    by_type={}
    for group in ("weak","switch","scope","path","uncertain","drift","resolvable","all"):
        part=[r for r in scores if r["kind"]==group or group=="all" or (group=="resolvable" and r["kind"]!="uncertain")]
        by_type[group]=dict(n=len(part),choices={k:sum(r["scores"][k]["exact_memory"] for r in part) for k in ARMS},
            plans={k:sum(r["plans"][k]["correct"] for r in part) for k in plans})
    effects={k:measures.paired(scores,"diary_v1",k,"exact_memory") for k in ARMS[1:]}
    receipt(OUT/"scores.json",dict(done=now(),seconds=perf_counter()-start,arms=totals,plans=plans,groups=by_type,
                 diff_vs=effects,raw=cost["receipt"],details=sha(OUT/"scored.json"),code=sha(Path(__file__)),
                 metric="Primary: exact memory choice against the frozen original roster and question. Invalid output "
                  "counts as wrong. Secondary native plans compare all effective fields after local state resolution. "
                  "10,000 paired resamples across the 50 original project clusters. Exploratory rerun on known scenarios."))
    for k,v in totals.items():
        print(k,v["exact_memory"],v["inputs"],v["outputs"],v["same_prompt"],v["same_ids"])
    print(plans,effects)


if __name__=="__main__":
    assert __debug__
    (construct if "--build" in sys.argv else evaluate)()
