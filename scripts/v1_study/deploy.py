"""Post-study product checks. Reuse immutable first outputs, no generation and no new test claims."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import perf_counter

from agentos_memory import (AgentMemory, Intent, Request, model_classifier, preference_fields,
                            SYSTEM_PROMPT, normalized_plan)
from agentos_memory.boundary import guarded

from .common import RUN, ROOT, read, save, receipt, verify_reader, sha, files, now
from . import native, embedding, measures, freeze

TARGET = RUN / "interface" / "release"
TARGET.mkdir(exist_ok=True, parents=True)


def regression():
    folder = RUN / "intent-transfer"
    prior = read(folder / "outcomes.json")
    raw, _ = verify_reader(folder)
    mapping = {r["key"]:r["job"] for r in read(folder/"evidence.json") if r["method"] == "json"}
    prompts = {row["key"]:row["user"] for row in read(folder/"jobs.json")["tasks"]}
    rows = []
    counts = {"guarded_4b":Counter(), "offline":Counter()}
    for row in prior:
        job = mapping[row["id"]]
        q = Request("demo", 1, row["text"])
        response = raw[job]
        def replay(prompt):
            assert prompts[job] == prompt
            return response["output"], response["finish"] == "eos"
        arms = {"guarded_4b":model_classifier(replay), "offline":None}
        result = {}
        for k, reader in arms.items():
            value = guarded(q, reader).intent
            result[k] = vars(value)
            counts[k].update(n=1, correct=int(value.action==row["label"]),
                             wrong_repeat=int(value.action=="repeat" and row["label"]!="repeat"),
                             asks=int(value.action=="clarify"))
        rows.append(dict(key=row["id"], expected=row["label"], results=result))
    save(TARGET / "intent-check.json",rows)
    return counts


def run():
    started = perf_counter()
    freeze.verify()
    src = RUN / "independent"
    assigned = RUN / "independent-front"
    jobs = read(assigned/"jobs.json")
    assert jobs["system"] == SYSTEM_PROMPT
    prompts = {v["key"]:v["user"] for v in jobs["tasks"]}
    cases, answers = measures.records("independent")
    responses, _ = native.assignments("independent")
    vec = embedding.load("independent")
    main = {row["id"]:row["main"] for row in read(src/"native/details.json")}
    assert len(main)==600
    rows = []
    requested = set()
    def reader(k):
        r = responses[k]
        def replay(prompt):
            assert prompt == prompts[r["key"]]
            assert k not in requested
            requested.add(k)
            return r["output"], r["finish"] == "eos"
        return replay
    names = ["facade_4b", "offline_typed_scope"]
    for c, label in zip(cases,answers,strict=True):
        y = {r["id"]:r for r in label["questions"]}
        history = []
        for e in c["events"]:
            if e["kind"] == "scope":
                fields = preference_fields(e["text"], reader((c["id"],e["id"],"edit")))
                history.append({**{k:v for k,v in e.items() if k not in {"op","days","scope"}},**fields})
            else:
                history.append(e)
        assert history == native.read_history(c, responses)[0]
        with AgentMemory(":memory:",c["id"],similarity=vec) as a, AgentMemory(":memory:",c["id"]) as b:
            a.record_batch(history)
            b.record_batch(history)
            for q in c["queries"]:
                qid = q["id"]
                a.classifier = model_classifier(reader((c["id"],qid,"intent")))
                request = {k:v for k,v in q.items() if k!="id"}
                plans = dict(zip(names,(a.suggest(request),b.suggest(request)),strict=True))
                scores = {name:measures.grade(result,y[qid]) for name,result in plans.items()}
                same = measures.strict(main[qid]["plan"],plans["facade_4b"].plan)
                rows.append(dict(id=qid,case=c["id"],cluster=label["cluster"],world=label["world"],
                  language=c["lang"],days=y[qid]["days"],intent=y[qid]["intent"],kind=y[qid]["kind"],
                  same_plan=same,scores=scores,plans={k:v.to_dict() for k,v in plans.items()}))
    save(TARGET/"rollout.json",rows)
    summary = measures.summarize(rows,names)
    checks = regression()
    result = dict(done=now(),seconds=perf_counter()-started, panels=summary, instructions=checks,
        identical=sum(r["same_plan"] for r in rows),replayed=len(requested),llm_calls=0,api_cny=0,
        input_tokens=0,output_tokens=0,rollout=sha(TARGET/"rollout.json"),
        check=sha(TARGET/"intent-check.json"),sources=files([Path(__file__),src/"native/details.json",
        assigned/"raw.jsonl",RUN/"intent-transfer/raw.jsonl",*list((ROOT/"agentos_memory").glob("*.py"))]),
        notice="Post-study integration regression. No new held-out claims. The offline arm receives the same "
               "already parsed preferences as the other arm. Dense and model use exact prior frozen records.")
    receipt(TARGET/"checks.json",result)
    print(result["identical"],result["replayed"],checks)
    print(summary["all"])


if __name__=="__main__":
    assert __debug__
    run()
