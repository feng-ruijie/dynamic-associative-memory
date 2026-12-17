"""Independent scoring, visibility and pairing checks. Only use label records after reconstructing histories."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from time import perf_counter
import json
from scripts.v1_study.common import RUN,ROOT,read,sha,files,now,save,receipt,verify_reader
from scripts.v1_study import independent,diary,recall,measures
from scripts.v1_study.comparison import parse_pick
from scripts.diary_bridge.prepare import OUT as FIX, process,validate
from scripts.v1_replay.ingest import OUT as REP
from .trial import WORK
from .ledger import get
from associative_memory.v1 import AgentMemory,Request,normalized_plan,parse_model
from scripts.v1_study import embedding


def expected(events,ref):
    # Reconstruct state, execution ID, configuration, human supplied override and complete action
    # separately from the generator and the engine. The latent target itself is stipulated.
    target=ref["target"]
    if target is None:
        return {"action":"clarify"}
    item,=[e for e in events if e["kind"]=="register" and e["task"]==target]
    args=dict(item["config"])
    state="ready"
    rid=fail=None
    for e in events:
        if e.get("task")!=target:
            continue
        if e["kind"]=="run":
            rid=e["run_id"]
            state=e["status"]
            if state=="failed":
                fail=rid
        if e["kind"]=="set_default":
            args.update(e["patch"])
        if e["kind"]=="repair":
            assert state=="failed" and e["run_id"]==fail
            state="ready"
            args.update(e["patch"])
    if ref["intent"]=="status":
        return dict(task=target,action="status",run_id=rid,status=state)
    if ref["intent"]=="inspect_failure" or state=="failed":
        return dict(task=target,action="inspect",run_id=fail)
    if state=="running":
        return dict(task=target,action="check",run_id=rid)
    if ref["workers"] is not None:
        args["workers"]=ref["workers"]
    assert set(item["roles"])==set(ref["materials"])
    for role,value in ref["materials"].items():
        e,=[e for e in events if e.get("role")==role and e.get("ref")==value and e["kind"]=="resource"]
        args[role]=e["value"]
    return dict(action="propose",tool=item["tool"],task=target,arguments=args)


def answers(folder,mapping,options):
    raw,cost=verify_reader(folder)
    links=read(folder/"evidence.json")
    prompts={j["key"]:j["user"] for j in read(folder/"jobs.json")["tasks"]}
    assert read(folder/"jobs.json")["system"]==recall.SYSTEM
    methods={}
    seen=set()
    for z in links:
        qid=z["key"]
        q=mapping[qid]
        k=z["job"]
        arm=z["method"]
        assert (qid,arm) not in seen
        seen.add((qid,arm))
        assert q["owner"]==z["case"]
        assert prompts[k].endswith(q["tail"])
        assert prompts[k].startswith("历史记忆 / Records\n")
        pick=parse_pick(raw[k],options[qid])
        good=pick==q["letter"]
        methods.setdefault(arm,Counter()).update(n=1,hits=int(good),invalid=int(pick is None),
              correct_asks=int(pick=="Q" and good))
    assert all(c["n"]==600 for c in methods.values())
    return methods


def run():
    t=perf_counter()
    validate()
    cases,labels=measures.records("independent")
    raw=read(FIX/"visible.json")
    qs=read(FIX/"requests.json")
    answers_front,_=verify_reader(FIX/"front")
    jobs={j["key"]:j["user"] for j in read(FIX/"front/jobs.json")["tasks"]}
    front={(r["key"],r["id"],r["method"]):r["job"] for r in read(FIX/"front/evidence.json")}
    enc=embedding.load(FIX/"log-vectors")
    assert len(front)==len(answers_front)==848
    original=read(RUN/"independent/native/details.json")
    original={e["id"]:e for e in original}
    oldplans={r["id"]:r["proposal"] for r in read(FIX/"plans.json")}
    opts=read(RUN/"matched/options.json")
    mapping={}
    results=Counter()
    counts=Counter()
    allplans=Counter()
    traces=[]
    txts=set()
    dev=read(RUN/"calibration/prefixes.json")
    seen={r["text"] for c in dev for r in c["queries"]}
    template_overlap=0
    assert {c["queries"][0]["project"] for c in dev}.isdisjoint(qs[c]["queries"][0]["project"] for c in qs)
    for i,(c,y) in enumerate(zip(cases,labels,strict=True)):
        owner=c["id"]
        from_source=qs[owner]
        requests=from_source["queries"]
        project,={q["project"] for q in requests}
        template_overlap+=sum(q["text"] in seen for q in requests)
        assert all(set(x)=={"stamp","content"} for x in raw[owner])
        imported=process(project,raw[owner])
        effects={}
        for event,prompt in imported.instructions.items():
            k=front[owner,event,"edit"]
            assert prompt==jobs[k]
            effects[event]=(answers_front[k]["output"],answers_front[k]["finish"]=="eos")
        prefix=imported.resolve(effects)
        assert max(e["time"] for e in prefix)<min(q["time"] for q in requests)
        assert len(prefix)==len(c["events"])
        rebuilt=dict(id=owner,lang=from_source["lang"],events=prefix,queries=requests)
        assert diary.history(rebuilt)[0]["content"]==raw[owner][0]["content"]
        assert [{f:z[f] for f in ("stamp","content")} for z in diary.history(rebuilt)]==raw[owner]
        with AgentMemory(":memory:",owner,similarity=enc) as mem:
            assert mem.record_batch(prefix)==len(prefix)
            watermark=mem.journal.db.total_changes
            preds={}
            for q in requests:
                qid=q["id"]
                k=front[owner,qid,"intent"]
                from associative_memory.v1 import instruction
                assert jobs[k]==instruction(q["text"],format="json")
                mem.classifier=lambda text:parse_model(answers_front[k]["output"],format="json",finished=answers_front[k]["finish"]=="eos")
                req=Request.from_input({a:b for a,b in q.items() if a!="id"})
                p=mem.compare(req,policies=("v1","decay","no_shift","no_link","no_context","no_scope"))
                assert all(measures.strict(v.plan,oldplans[qid]["plan"] if method=="v1" else original[qid]["alternatives"][method]["plan"])
                           for method,v in p.items())
                preds[qid]=p
            assert mem.journal.db.total_changes==watermark
        # Only now use simulated latent answers.
        assert (c,y)==independent.make(i//2,i%2)
        if i%2:
            previous=cases[i-1]
            assert [{**q,"id":""} for q in previous["queries"]]==[{**q,"id":""} for q in requests]
            assert [(z["time"],z["kind"],z.get("task")) for z in previous["events"]]==[
                    (z["time"],z["kind"],z.get("task")) for z in c["events"]]
        reference={q["id"]:q for q in y["questions"]}
        for q in requests:
            qid=q["id"]
            txts.add(q["text"])
            label=reference[qid]
            kind=label["kind"]
            assert expected(prefix,label)==label["plan"]
            assert qid not in mapping
            op=recall.options(rebuilt,q)
            assert op==opts[qid]
            letter,=[s for s,v in op.items() if v==dict(task=label["target"],materials=label["materials"])]
            tail="\n候选 / Options\n"+recall.display_options(rebuilt,op)+"\n当前请求 / Request\n"+diary.query_text(rebuilt,q)+"\n只返回含 pick 字段的 JSON 对象。"
            mapping[qid]=dict(owner=owner,tail=tail,letter=letter)
            if q["task"]:
                assert kind=="path" and q["task"] in q["text"]
            base=original[qid]
            for method,pred in dict(v1=base["main"],**base["alternatives"]).items():
                valid=measures.strict(normalized_plan(pred["plan"]),label["plan"]) and not base["scores"][method]["invalid"]
                assert int(valid)==base["scores"][method]["correct"]
                allplans[method]+=valid
            gaps=[]
            if kind=="path":
                chain=[q["task"]]+[label["materials"][d] for d in ("script","source","preset")]
                if any(not any(e.get("source")==a and e.get("destination")==b for e in prefix) for a,b in zip(chain,chain[1:])):
                    gaps.append("unobserved_link")
            if kind in ("drift","weak","switch"):
                if not any(e["kind"]=="choice" and e.get("view")==q["view"] and e.get("context")==q["context"]
                           and e["task"]==label["target"] and not e.get("once") for e in prefix):
                    gaps.append("unobserved_joint_task")
            counts.update(gaps)
            for method,p in preds[qid].items():
                results[method]+=measures.strict(normalized_plan(p.plan),label["plan"])
            traces.append(dict(qid=qid,case=owner,kind=kind,questionable_support=gaps,
                   ok_v1=base["scores"]["v1"]["correct"],ok_decay=base["scores"]["decay"]["correct"]))
    assert len(mapping)==len(traces)==600
    for method,v in allplans.items():
        assert v==get(4)["metrics"]["methods"][method]["correct"]
    for method,n in results.items():
        assert n==allplans[method]
    by_arm={}
    for name,folder in (("matched",RUN/"matched"),("replay",REP/"read"),("bridge",FIX/"select")):
        choices=answers(folder,mapping,opts)
        for arm,values in choices.items():
            gold=(get(3)["panels"]["all"]["methods"][arm]["exact_memory"] if name=="matched" else
                  get(1)["decisions"]["arms"][arm]["exact_memory"] if name=="replay" else get(0)["metrics"]["metrics"]["correct"])
            assert values["hits"]==gold
        by_arm[name]=choices
    save(WORK/"v1-audit-items.json",traces)
    out=dict(done=now(),seconds=perf_counter()-t,plans=allplans,served=results,choices=by_arm,
             unique_utterances=len(txts),dev_utterance_overlap=template_overlap,missing_direct_support=counts,
             terminal=600,source_only_inference=True,source=files([Path(__file__),WORK/"v1-audit-items.json"]),
             note="Known generator used only to verify labels after prediction. Latent targets are assumptions. "
                  "Missing explicit support is a limit on inference, not an exclusion rule.",
             input_tokens=0,output_tokens=0,api_cny=0)
    receipt(WORK/"v1-audit.json",out)
    print(results,counts,template_overlap,len(txts))


if __name__=="__main__":
    assert __debug__
    run()
