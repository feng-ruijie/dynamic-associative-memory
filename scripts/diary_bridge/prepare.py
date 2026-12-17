"""Use only visible diary text and host request metadata for ingestion, then lock fresh reader calls."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from time import perf_counter
import sys,json

from agentos_memory.diary import Entry,parse_diary
from scripts.v1_study.common import ROOT,SRC,READER,RUN,read,files,sha,now,receipt,save,key,prepare_jobs
from scripts.v1_study import diary,frontend,embedding,freeze

HERE=Path(__file__).parent
PREVIOUS=ROOT/"runs/agent-memory-replay-20261216"
OUT=ROOT/"runs/diary-bridge-20261217-r2"
SOURCE=RUN/"lightmem/diaries.json"
FRONT=OUT/"front"
VECTORS=OUT/"log-vectors"
SELECT=OUT/"select"
PARSER=ROOT/"agentos_memory/diary.py"


def process(project,history):
    entries=[Entry.stamped(d["stamp"],d["stamp"],d["content"]) for d in history]
    return parse_diary(project,entries)


def visible(row):
    return {k:v for k,v in row.items() if k not in ("time","id","origin_sha256","op","scope","days")}


def dev():
    t=perf_counter()
    output=[]
    for cohort in ("development","calibration"):
        for case in read(RUN/cohort/"prefixes.json"):
            logs=diary.history(case)
            plan=process(case["events"][0]["project"],logs)
            same=[visible(a)==visible(b) and a["time"]//86400000==b["time"]//86400000
                  for a,b in zip(case["events"],plan.rows,strict=True)]
            assert all(same)
            output.append(dict(id=case["id"],cohort=cohort,n=len(same),matches=sum(same),checks=same))
    save(OUT/"development.json",output)
    receipt(OUT/"dev-report.json",dict(done=now(),seconds=perf_counter()-t,
        checks=sha(OUT/"development.json"),cases=len(output),n=sum(r["n"] for r in output),matched=sum(r["matches"] for r in output),
        input_tokens=0,output_tokens=0,api_cny=0,parser=sha(PARSER),
        notes="Round-trip test on related development variants, not independent users. Compare visible fields, "
              "day, multiplicity and chronological order. No scope truth, original event key or exact time of day."))
    print(read(OUT/"dev-report.json"))


def validate():
    freeze.verify()
    cfg=read(OUT/"policy.json")
    assert all(sha(ROOT/name)==v for name,v in cfg["frozen"].items())
    return cfg


def lock():
    freeze.verify()
    assert sha(SOURCE)==sha(RUN/"lightmem-covered/diaries.json")
    assert read(OUT/"dev-report.json")["parser"]==sha(PARSER)
    assert not (OUT/"policy.json").exists()
    save(OUT/"policy.json",dict(registered=now(),previous=sha(PREVIOUS/"policy.json"),
        frozen=files([PARSER,Path(__file__),HERE/"evaluate.py",ROOT/"tests/test_diary_bridge.py",
          ROOT/"agentos_memory/scope.py",ROOT/"agentos_memory/_core.py",SOURCE,READER,
          RUN/"protocol.json",PREVIOUS/"scores.json",PREVIOUS/"account.json",
          RUN/"matched/options.json",PREVIOUS/"read/jobs.json",PREVIOUS/"read/evidence.json",
          OUT/"dev-report.json",*(SRC/(k+".py") for k in ("native","recall","frontend","external","measures","vectors","embedding","diary"))]),
        protocol="Paired regression on 100 existing histories and the same 600 simulated requests. "
         "First recover source-visible events from timestamps and literal diary text. No source IDs, reference "
         "events or interpreted effects. Use host project boundaries, language and current request metadata. "
         "Only preference text and current requests require fresh 4B interpretation. No fallback to original events. "
         "Receipt keys and within-day times are synthetic. Unknown or broken statements must produce review errors. "
         "Re-encode extracted events with Qwen3-Embedding-0.6B BF16 and score a fresh 4B read of V1 evidence. "
         "Frozen options, query, prompt, threshold, 12 records, 1536 evidence tokens, one strict answer. "
         "No truncation or retry of returned outputs. Native complete plans and memory choices reported separately.",
        cohort="Known bilingual, machine-formatted project journals. Format-aware import, not free chat. "
          "No claim of generalization. Compare to previous diary, typed and LightMem raw first generations without "
          "running or selecting new baseline answers.",model="Qwen3.5-4B BF16, greedy, no thinking",
          raw_limit=2048,context=16384,api_cny=0))
    print(sha(OUT/"policy.json"))


def build():
    t=perf_counter()
    validate()
    # Strip all history metadata except date and text before passing anything to the importer.
    logs={c["id"]:[{k:r[k] for k in ("stamp","content")} for r in c["history"]] for c in read(SOURCE)}
    clients={c["id"]:dict(lang=c["lang"],queries=c["queries"]) for c in read(RUN/"independent/prefixes.json")}
    assert logs.keys()==clients.keys() and len(logs)==100
    assert sum(len(v) for v in logs.values())==1490
    save(OUT/"visible.json",logs)
    save(OUT/"requests.json",clients)
    stages=[]
    proof=[]
    prompts=[]
    links=[]
    for owner,history in logs.items():
        client=clients[owner]
        project,={q["project"] for q in client["queries"]}
        plan=process(project,history)
        assert max(e["time"] for e in plan.rows)<min(q["time"] for q in client["queries"])
        stages.append(dict(id=owner,events=list(plan.rows),**client))
        proof.append(dict(case=owner,events=plan.sources))
        def add(ident,method,text):
            job=key("sourceimport",ident,owner,method)
            prompts.append(dict(key=job,user=text))
            links.append(dict(job=job,key=owner,id=ident,method=method))
        for q in client["queries"]:
            add(q["id"],"intent",frontend.it.instruction(q["text"],format="json"))
        for event,prompt in plan.instructions.items():
            add(event,"edit",prompt)
    save(VECTORS/"prefixes.json",stages)
    save(OUT/"provenance.json",proof)
    counts=Counter(e["kind"] for c in stages for e in c["events"])
    save(OUT/"import.json",dict(done=now(),seconds=perf_counter()-t,stages=sha(VECTORS/"prefixes.json"),
          origins=sha(OUT/"provenance.json"),input=sha(OUT/"visible.json"),clients=sha(OUT/"requests.json"),
          days=sum(map(len,logs.values())),histories=len(stages),events=sum(counts.values()),by_type=counts,
          direct_model_calls=0,input_tokens=0,output_tokens=0,api_cny=0))
    prepare_jobs(FRONT,frontend.BASE,prompts,links,664732,dict(input=sha(OUT/"import.json"),
       types=dict(Counter(r["method"] for r in links)),frozen=sha(OUT/"policy.json")),sources=[PARSER,Path(__file__)])
    embedding.prepare(VECTORS)
    print(counts)


if __name__=="__main__":
    assert __debug__
    {"dev":dev,"lock":lock,"build":build}[sys.argv[1]]()
