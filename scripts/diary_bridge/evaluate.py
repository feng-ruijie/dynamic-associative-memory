"""Fresh serving, then independent post-hoc comparison to sealed baselines."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import sys

from agentos_memory.diary import ImportPlan
from associative_memory.v1 import AgentMemory,Request,parse_model
from scripts.v1_study import recall,measures,embedding,external
from scripts.v1_study.common import ROOT,RUN,read,sha,files,now,save,receipt,key,verify_reader,prepare_jobs
from scripts.v1_study.comparison import parse_pick
from scripts.v1_study.account import reader,subtotal
from .prepare import PREVIOUS,OUT,FRONT,VECTORS,SELECT,SOURCE,validate,visible

REFERENCE=RUN/"matched"
CATEGORIES=("weak","drift","switch","path","scope","uncertain")


def construct():
    validate()
    t=perf_counter()
    replies,_=verify_reader(FRONT)
    assignments={(z["key"],z["id"],z["method"]):replies[z["job"]] for z in read(FRONT/"evidence.json")}
    assert len(assignments)==len(replies)
    meta=read(OUT/"import.json")
    assert meta["stages"]==sha(VECTORS/"prefixes.json")
    assert meta["origins"]==sha(OUT/"provenance.json")
    encoder=embedding.load(VECTORS)
    prompts={r["key"]:r["user"] for r in read(PREVIOUS/"read/jobs.json")["tasks"]}
    originals={(r["key"],r["method"]):prompts[r["job"]] for r in read(PREVIOUS/"read/evidence.json")}
    typed={r["key"]:r for r in read(FRONT/"jobs.json")["tasks"]}
    cases=read(VECTORS/"prefixes.json")
    evidence=[]
    links=[]
    jobs=[]
    plans=[]
    written=[]
    timings=Counter()
    # Only the query and option suffix are common. No reference history or answer is read here.
    with TemporaryDirectory() as tmp:
        db=Path(tmp)/"bridge.db"
        for c in cases:
            owner=c["id"]
            project,={q["project"] for q in c["queries"]}
            plan=ImportPlan(project,tuple(c["events"]),())
            signals={}
            for eid,prompt in plan.instructions.items():
                reply=assignments[owner,eid,"edit"]
                assert typed[reply["key"]]["user"]==prompt
                signals[eid]=(reply["output"],reply["finish"]=="eos")
            events=plan.resolve(signals)
            written.append(dict(case=owner,events=events))
            started=perf_counter()
            with AgentMemory(db,owner) as mem:
                assert mem.record_batch(events)==len(events)
            timings["commit_seconds"]+=perf_counter()-started
            with AgentMemory(db,owner,similarity=encoder) as mem:
                for q in c["queries"]:
                    qid=q["id"]
                    response=assignments[owner,qid,"intent"]
                    intent=parse_model(response["output"],format="json",finished=response["finish"]=="eos")
                    req=Request.from_input({k:v for k,v in q.items() if k!="id"})
                    started=perf_counter()
                    mem.classifier=lambda _,intent=intent:intent
                    proposal=mem.suggest(req)
                    timings["native_seconds"]+=perf_counter()-started
                    plans.append(dict(case=owner,id=qid,proposal=proposal.to_dict()))
                    started=perf_counter()
                    snap=mem.snapshot(project,before=q["time"])
                    if (q["task"] and q["task"] not in snap.visible) or not snap.by_id:
                        records=[]
                    else:
                        records=recall.scored_evidence(c,snap,q,encoder)["v1_evidence"]
                    assert all(z["id"] in snap.by_id for z in records)
                    packed=recall.pack(records,bounded=True)
                    timings["retrieval_pack_seconds"]+=perf_counter()-started
                    assert packed["n"]<=recall.K and packed["evidence_tokens"]<=recall.BUDGET
                    sep="\n候选 / Options\n"
                    suffixes={originals[qid,arm].rsplit(sep,1)[1] for arm in
                              ("typed_v1","diary_v1","lightmem","lightmem_covered")}
                    suffix,=suffixes
                    user="历史记忆 / Records\n"+packed["body"]+sep+suffix
                    job=key("bridge",owner,qid)
                    jobs.append(dict(key=job,user=user))
                    links.append(dict(key=qid,job=job,case=owner,method="source_v1"))
                    evidence.append(dict(key=qid,job=job,owner=owner,records=packed["ids"],used=packed["n"],
                           skipped=packed["skipped"],tokens=packed["evidence_tokens"],
                           same_prompt=user==originals[qid,"typed_v1"]))
                assert mem.journal.db.total_changes==0
    assert len(plans)==len(jobs)==600
    save(OUT/"events.json",written)
    save(OUT/"plans.json",plans)
    save(OUT/"packing.json",evidence)
    save(OUT/"timing.json",dict(done=now(),seconds=perf_counter()-t,timing=timings))
    prepare_jobs(SELECT,recall.SYSTEM,jobs,links,616303,dict(policy=sha(OUT/"policy.json"),n=600,
         sources=files([FRONT/"raw.jsonl",VECTORS/"vectors.npz",VECTORS/"prefixes.json",
                         OUT/"packing.json",OUT/"events.json",OUT/"plans.json"])),sources=[Path(__file__)])
    print("identical to typed",sum(z["same_prompt"] for z in evidence),"empty",sum(not z["used"] for z in evidence))


def evaluate():
    t=perf_counter()
    validate()
    replies,meta=verify_reader(SELECT)
    front=reader(FRONT)
    reads=reader(SELECT)
    prior=read(PREVIOUS/"account.json")
    old={r["id"]:r for r in read(PREVIOUS/"scored.json")}
    config=read(SELECT/"setup.json")["protocol"]
    assert all(sha(ROOT/k)==v for k,v in config["sources"].items())
    cases,labels=measures.records("independent")
    options=read(REFERENCE/"options.json")
    answer={e["key"]:replies[e["job"]] for e in read(SELECT/"evidence.json")}
    requests={e["key"]:e for e in read(OUT/"packing.json")}
    native={e["id"]:e["proposal"] for e in read(OUT/"plans.json")}
    events={c["case"]:c["events"] for c in read(OUT/"events.json")}
    previous={r["id"]:r["result"] for r in read(PREVIOUS/"native-plans.json") if r["arm"]=="typed_v1"}
    outcome=[]
    equality=[]
    by_kind=Counter()
    matched=Counter()
    count=Counter()
    for c,truth in zip(cases,labels,strict=True):
        owner=c["id"]
        assert owner==truth["id"]
        # Evaluate only after both output files are fixed. Event IDs and within-day clock ticks
        # are intentionally regenerated. Exact chronology, dates and all visible fields remain checked.
        observed=events[owner]
        stamps=Counter(r["time"]//86400000 for r in observed)
        count.update(histories=1,days=len(stamps),no_task=int(not any(r["kind"]=="register" for r in observed)))
        for i in range(max(len(c["events"]),len(observed))):
            a=c["events"][i] if i<len(c["events"]) else None
            b=observed[i] if i<len(observed) else None
            same=bool(a and b and a["time"]//86400000==b["time"]//86400000 and measures.strict(visible(a),visible(b)))
            k=a["kind"] if a else "extra"
            by_kind[k]+=1
            matched[k]+=int(same)
            if k=="scope" and b:
                target={v:a.get(v,g) for v,g in [("op","ignore"),("scope","none"),("days",0)]}
                if target["op"]=="once":
                    target["op"]="ignore"
                count["scope_effect_matched"]+=int(all(b.get(v)==w for v,w in target.items()))
            equality.append(dict(case=owner,old=a["id"] if a else None,new=b["id"] if b else None,kind=k,same=same))
        for gold in truth["questions"]:
            qid=gold["id"]
            native_row=native[qid]
            invalid=native_row["intent"]["reason"] in ("invalid","unfinished") or native_row["reason"]=="invalid"
            exact=not invalid and measures.strict(measures.normalized_plan(native_row["plan"]),gold["plan"])
            extra=not invalid and not exact and native_row["plan"]["action"]=="clarify"
            got=answer[qid]
            pick=external.answer(got,options[qid])
            expected=dict(task=gold["target"],materials=gold["materials"])
            letter,=[k for k,x in options[qid].items() if x==expected]
            correct=int(measures.strict(pick,expected))
            assert correct==(parse_pick(got,options[qid])==letter)
            rec=requests[qid]
            count.update(correct=correct,invalid_choice=int(pick is None),asks=int(bool(pick and pick["task"] is None)),
                      plans_correct=int(exact),extra=int(extra),wrong=int(not exact and not extra),
                      no_evidence=int(rec["used"]==0),evidence_tokens=rec["tokens"],
                      same_as_typed=int(rec["same_prompt"]),same_plan=int(measures.strict(native_row["plan"],previous[qid]["plan"])))
            outcome.append(dict(id=qid,case=owner,kind=gold["kind"],cluster=truth["cluster"],
                choice=pick,gold=expected,expected_letter=letter,predicted_letter=parse_pick(got,options[qid]),
                plan_correct=bool(exact),scores={**old[qid]["scores"],"source_v1":dict(exact_memory=correct)}))
    assert len(outcome)==len(set(answer))==len(old)==600
    effects={k:measures.paired(outcome,"source_v1",k,"exact_memory") for k in old[outcome[0]["id"]]["scores"]}
    groups={}
    for name in (*CATEGORIES,"resolvable","all"):
        part=[r for r in outcome if r["kind"]==name or name=="all" or (name=="resolvable" and r["kind"]!="uncertain")]
        groups[name]=dict(n=len(part),native=sum(r["plan_correct"] for r in part),
                  choices={k:sum(r["scores"][k]["exact_memory"] for r in part) for k in outcome[0]["scores"]})
    save(OUT/"event-check.json",equality)
    save(OUT/"scores.json",outcome)
    vector=read(VECTORS/"vector.done.json")
    assert vector["output"]==sha(VECTORS/"vectors.npz") and vector["truncated"]==0
    assert vector["weights"]==read(RUN/"independent/vector.done.json")["weights"]
    for path in (FRONT,SELECT):
        env=read(path/"environment-0.json")
        ref=read(PREVIOUS/"read/environment-0.json")
        assert all(env[k]==ref[k] for k in ("model","dtype","weights","tokenizer","config","accelerator"))
    sub=dict(writer=front["parts"]["edit"],intent=front["parts"]["intent"],reader=subtotal(reads),
             overall=subtotal(front,reads),native=subtotal(front))
    result=dict(done=now(),seconds=perf_counter()-t,code=sha(Path(__file__)),metrics=count,expected=by_kind,
        matched=matched,groups=groups,compared_to=effects,scored=sha(OUT/"scores.json"),
        audit=sha(OUT/"event-check.json"),costs=sub,front=front,reader=reads,vector=vector,
        timing=read(OUT/"timing.json"),api_cny=0,prior_costs=prior["shared"],
        notes="Same source diary text, new format-aware importer. New front, vectors, native plans and 600 "
              "fresh reader calls. Prior comparators are the complete December 16 replication. No per-case repairs.")
    receipt(OUT/"report.json",result)
    print(dict(count),by_kind,matched,sub)


if __name__=="__main__":
    assert __debug__
    (construct if "--build" in sys.argv else evaluate)()
