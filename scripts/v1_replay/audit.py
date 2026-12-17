"""Check event attrition and all reader choices after the replay is sealed."""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter
import json
from scripts.v1_study.common import RUN,ROOT,read,sha,files,save,receipt,now,verify_reader
from scripts.v1_study.comparison import parse_pick
from scripts.v1_study.tails import scan,summarize
from .ingest import OUT,WRITER,ARMS,DIARIES,verify
from .compare import READ,CONTROL,SOURCE,CONTROL_KEYS
from .rebuild import OLD_DENSE,DENSE


def identify(e):
    k=e["kind"]
    fields=dict(choice=["view","context","task"],link=["source","destination"],scope=["view","task","text"],
                resource=["role","ref","value"],register=["task","title","tool","config","roles"])
    data=[e.get(key) for key in fields[k]]
    if k=="choice":
        data.extend((e["accepted"],e.get("once",False)))
    return k,e["time"]//86400000,json.dumps(data,ensure_ascii=False,separators=(",",":"),sort_keys=True)


def attrition():
    verbatim=read(OUT/"parsed.json")
    old=read(OLD_DENSE/"prefixes.json")
    new=read(DENSE/"prefixes.json")
    details=[]
    totals=defaultdict(Counter)
    task_count={}
    for c,d in zip(old,new,strict=True):
        w=c["id"]
        assert d["id"]==w and c["queries"]==d["queries"]
        record={}
        for k in ("register","resource","choice","link","scope"):
            orig,parsed,saved=(Counter(identify(e) for e in events if e["kind"]==k)
                             for events in (c["events"],verbatim[w],d["events"]))
            triple=dict(source=sum(orig.values()),parsed=sum(parsed.values()),accepted=sum(saved.values()),
                        match_before_schema=sum((orig&parsed).values()),match_after_schema=sum((orig&saved).values()))
            assert not saved-parsed
            record[k]=triple
            totals[k].update(triple)
        task_count[w]=record["register"]["accepted"]
        details.append(dict(id=w,groups=record))
    save(OUT/"attrition.json",details)
    return totals,task_count


def run():
    start=perf_counter()
    verify()
    totals,registered=attrition()
    outcomes=read(OUT/"scored.json")
    assert sha(OUT/"scored.json")==read(OUT/"scores.json")["details"]
    for k in totals:
        assert totals[k]["match_after_schema"]==read(OUT/"account.json")["extraction"][k]["matched"]
    raw,rc=verify_reader(READ)
    asked=read(READ/"jobs.json")
    jobtext={a["key"]:a["user"] for a in asked["tasks"]}
    bank={r["job"]:r for r in read(READ/"packing.json")}
    table=read(SOURCE/"options.json")
    old_queries={row["id"]:row["text"] for c in read(DIARIES) for row in c["questions"]}
    blocked=Counter(r["reason"] for r in read(OUT/"rejected.json"))
    syntax=Counter(r["reason"] for r in read(OUT/"parse-errors.json"))
    visited=set()
    grouped=defaultdict(lambda:defaultdict(Counter))
    for r in outcomes:
        qid=r["id"]
        suffix=None
        for method in ARMS:
            job=r["results"][method]["job"]
            assert job not in visited
            visited.add(job)
            current=jobtext[job].rsplit("\n候选 / Options\n",1)
            assert len(current)==2
            if suffix is not None:
                assert current[-1]==suffix
            suffix=current[-1]
            assert old_queries[qid] in suffix
            assert bank[job]["tokens"]<=1536 and bank[job]["used"]<=12
            choice=parse_pick(raw[job],table[qid])
            hit=choice==r["gold"]
            assert hit==r["scores"][method]["exact_memory"]
            groups=["all",r["kind"],"must_ask" if r["gold"]=="Q" else "answerable",
                    "no_registered_task" if not registered[r["case"]] else "with_registered_task",
                    "empty" if bank[job]["used"]==0 else "nonempty"]
            for group in groups:
                grouped[group][method].update(n=1,hits=int(hit),empty=int(not bank[job]["used"]),invalid=int(choice is None),
                      asked=int(choice=="Q"),true_asks=int(choice=="Q" and hit),evidence_tokens=bank[job]["tokens"])
    assert len(visited)==len(raw)==2400
    control,_=verify_reader(CONTROL)
    old,_=verify_reader(RUN/"independent-front")
    assert set(control)==set(old)
    control_count=sum(r["raw_ids"]==old[k]["raw_ids"] for k,r in control.items())
    limit=read(WRITER/"lock.json")["max_new_tokens"]
    data="\n".join(json.dumps(dict(json.loads(s),limit=limit)) for s in (WRITER/"raw.jsonl").read_bytes().splitlines()).encode()
    batches=scan(data,arm="writer",part="writer",phase="day")
    save(OUT/"writer-batches.json",batches)
    receipt(OUT/"audit.json",dict(done=now(),seconds=perf_counter()-start,events=totals,
           case_count=len(registered),no_registration=sum(v==0 for v in registered.values()),
           outputs=grouped,verified=len(visited),unchanged_front=control_count,
           writer=summarize(batches),schema_errors=blocked,parse_errors=syntax,
           input_tokens=0,output_tokens=0,api_cny=0,artifacts=files([Path(__file__),READ/"jobs.json",
               READ/"raw.jsonl",READ/"packing.json",OUT/"scored.json",OUT/"attrition.json",OUT/"writer-batches.json"]),
           note="Post-hoc diagnostics. Exact field and date matches preserve within-day multiplicity. "
                "No changes to choices or eligibility. Empty representations still submitted for a first answer."))
    print(dict(totals))
    for k in ("all","answerable","must_ask","empty","no_registered_task"):
        print(k,{arm:(v["n"],v["hits"],v["asked"]) for arm,v in grouped[k].items()})


if __name__=="__main__":
    assert __debug__
    run()
