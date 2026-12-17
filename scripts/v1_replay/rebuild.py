"""Prepare the typed control, preference writes, and a fresh index for each representation."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import json,sys
from collections import Counter

from associative_memory import directive_ledger
from associative_memory.v1 import AgentMemory
from associative_memory.v1.journal import Snapshot,canonical
from scripts.v1_study import embedding,frontend,native
from scripts.v1_study.common import RUN,SRC,save,files,sha,read,key,now,receipt,prepare_jobs,verify_reader
from .ingest import OUT,DIARIES,verify,parse

TYPED=OUT/"control"
EDIT=OUT/"edits"
DENSE=OUT/"diary-vectors"
OLD_DENSE=OUT/"control-vectors"


def control():
    verify()
    source=RUN/"independent-front"
    original=read(source/"jobs.json")
    ordered=read(source/"evidence.json")
    jobs={r["key"]:r for r in original["tasks"]}
    prepare_jobs(TYPED,original["system"],[jobs[z["job"]] for z in ordered],ordered,664732,
                 dict(type="Original typed input replication",previous=sha(source/"lock.json"),
                      freeze=sha(OUT/"policy.json")),sources=(Path(__file__),))
    assert sha(TYPED/"jobs.json")==sha(source/"jobs.json")
    save(OLD_DENSE/"prefixes.json",read(RUN/"independent/prefixes.json"))
    embedding.prepare(OLD_DENSE)
    assert sha(OLD_DENSE/"texts.json")==sha(RUN/"independent/texts.json")
    print("typed jobs and vector inputs byte-identical")


def preferences():
    parse()
    model=read(OUT/"parsed.json")
    links=[]
    jobs=[]
    for owner,rows in model.items():
        for item in rows:
            if item["kind"]!="scope":
                continue
            job=key("diary_preference",owner,item["id"])
            links.append(dict(job=job,key=owner,id=item["id"],method="edit"))
            jobs.append(dict(key=job,user=frontend.WRITE+item["text"]))
    assert jobs
    prepare_jobs(EDIT,frontend.BASE,jobs,links,664732,dict(type="Only preferences extracted from the diary",
            source=sha(OUT/"parsed.json"),template=sha(SRC/"frontend.py")),sources=(Path(__file__),))


def assignments(folder):
    replies,cost=verify_reader(folder)
    mapping={(r["key"],r["id"],r["method"]):replies[r["job"]] for r in read(folder/"evidence.json")}
    assert len(mapping)==len(replies)
    return mapping,cost


def usable(row):
    if row["kind"]=="register" and not isinstance(row["config"],dict):
        raise ValueError("bad configuration")
    if row["kind"]=="resource" and not isinstance(row["value"],str):
        raise ValueError("resource code must be a string")
    if row["kind"] in ("repair","set_default") and not isinstance(row["patch"],dict):
        raise ValueError("missing patch")
    canonical(row)


def diary_bank():
    t=perf_counter()
    verify()
    assert sha(OUT/"parsed.json")==read(OUT/"parsed-summary.json")["output"]
    profiles=read(OUT/"parsed.json")
    edits,cost=assignments(EDIT)
    # Expose only client metadata and the current request from the original task files.
    # No original event rows, manually assigned operation fields, plans, or answers enter this bank.
    requests={c["id"]:(c["lang"],c["queries"]) for c in read(RUN/"independent/prefixes.json")}
    dates={x["id"]:[e["stamp"] for e in x["history"]] for x in read(DIARIES)}
    assert requests.keys()==profiles.keys()==dates.keys()
    cases=[]
    rejected=[]
    score=Counter()
    for owner,events in profiles.items():
        lang,queries=requests[owner]
        project,={x["project"] for x in queries}
        snapshot=Snapshot(project,min(x["time"] for x in queries),0)
        accepted=[]
        for e in events:
            row=dict(e,project=project)
            if e["kind"]=="scope":
                out=edits[owner,e["id"],"edit"]
                code=out["output"].strip() if out["finish"]=="eos" else None
                effect=directive_ledger.edit_code(code)
                row.update(asdict(effect))
                score.update(scope_seen=1,invalid_scope=int(effect.op=="invalid"))
            try:
                usable(row)
                snapshot.apply(row)
            except (TypeError,ValueError,KeyError,OverflowError) as error:
                rejected.append(dict(case=owner,id=row["id"],kind=e["kind"],reason=str(error)))
                # Restore a clean prefix even if a validator touched intermediate state before rejecting.
                snapshot=Snapshot(project,min(x["time"] for x in queries),0)
                for prev in accepted:
                    snapshot.apply(prev)
                continue
            accepted.append(row)
        with AgentMemory(":memory:",owner) as memory:
            assert memory.record_batch(accepted)==len(accepted)
        score.update(histories=1,accepted=len(accepted),registered=len(snapshot.visible),
              links=len(snapshot.links),uses=len(snapshot.uses),no_tasks=int(not snapshot.visible),
              days_with_events=len({r["time"]//86400000 for r in accepted}))
        cases.append(dict(id=owner,lang=lang,events=accepted,queries=queries))
    save(DENSE/"prefixes.json",cases)
    save(OUT/"rejected.json",rejected)
    receipt(OUT/"bank-summary.json",dict(done=now(),seconds=perf_counter()-t,report=score,rejected=len(rejected),
             rejected_by_kind=Counter(r["kind"] for r in rejected),source=sha(OUT/"parsed.json"),code=sha(Path(__file__)),
             output=sha(DENSE/"prefixes.json"),reason_log=sha(OUT/"rejected.json")))
    print(read(OUT/"bank-summary.json"))
    embedding.prepare(DENSE)


if __name__=="__main__":
    assert __debug__
    {"control":control,"preferences":preferences,"bank":diary_bank}[sys.argv[1]]()
