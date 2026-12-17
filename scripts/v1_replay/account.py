"""Auditable costs and diagnostics, with fresh and shared computation kept separate."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from time import perf_counter
import json,math

from scripts.v1_study.common import (ROOT,RUN,read,save,sha,now,receipt,files,verify_reader)
from scripts.v1_study.account import subtotal,reader,writer
from .ingest import OUT,WRITER,verify,ARMS,DIARIES
from .rebuild import TYPED,EDIT,DENSE,OLD_DENSE
from .compare import READ


def tokens(part):
    spec=reader(part)
    raw,cost=verify_reader(part)
    env=cost["environment"]
    reference=read(RUN/"independent-front/environment-0.json")
    for field in ("dtype","config","tokenizer","model","weights","attention","transformers","accelerator"):
        assert env[field]==reference[field],field
    log=(part/"read.log").read_text(encoding="utf8")
    assert spec["calls"]==len(raw)
    extra=dict(split_oom=log.count("OOM without output"),batch_count=cost["batches"],
              max_input=cost["max_input"],max_output=cost["max_output"],model=env["model"],gpu=env["accelerator"])
    return dict(**spec,verification=extra)


def trace(p):
    lock=read(p/"vectors.lock.json")
    done=read(p/"vector.done.json")
    assert done["output"]==sha(p/"vectors.npz") and lock["input"]==sha(p/"texts.json")
    assert (p/"embed.exit").read_text().strip()=="0" and done["truncated"]==0
    return {k:done[k] for k in ("n","dimension","input_tokens","max_input","model","dtype","truncated","seconds",
                                "model_seconds","weights","tokenizer","output","api_cny")}


def compare_extraction():
    """Evaluate post hoc only, after the answer ledger exists. No gold data used for model prompts."""
    def event(e):
        k=e["kind"]
        if k=="choice":
            fact=[e["task"],e["view"],e["context"],e["accepted"],e.get("once",False)]
        elif k=="link":
            fact=[e["source"],e["destination"]]
        elif k=="scope":
            fact=[e["task"],e["view"],e["text"]]
        elif k=="register":
            fact=[e["task"],e["title"],e["tool"],e["config"],e["roles"]]
        elif k=="resource":
            fact=[e["role"],e["ref"],e["value"]]
        else:
            fact={key:value for key,value in e.items() if key not in ("time","id","kind","project")}
        return k,e["time"]//86400000,json.dumps(fact,ensure_ascii=False,sort_keys=True)
    buckets={}
    details=[]
    for a,b in zip(read(OLD_DENSE/"prefixes.json"),read(DENSE/"prefixes.json"),strict=True):
        assert a["id"]==b["id"]
        src=Counter(event(e) for e in a["events"])
        actual=Counter(event(e) for e in b["events"])
        found=src&actual
        owner={}
        for group in sorted({e[0] for e in set(src)|set(actual)}):
            def count(items):
                return sum(n for key,n in items.items() if key[0]==group)
            row=dict(expected=count(src),produced=count(actual),matched=count(found))
            owner[group]=row
            buckets.setdefault(group,Counter()).update(row)
        details.append(dict(case=a["id"],counts=owner))
    save(OUT/"extraction-check.json",details)
    return buckets


def main():
    t=perf_counter()
    verify()
    assert sha(OUT/"scored.json")==read(OUT/"scores.json")["details"]
    assert all(read(OUT/arm/"summary.json")["mismatched"]==0 for arm in ("recount-original","recount-fresh"))
    scores=read(OUT/"scores.json")
    current={p.name:tokens(p) for p in [WRITER,TYPED,EDIT,READ]}
    total=subtotal(*current.values())
    prior=read(RUN/"costs.json")["logical_600"]
    actual=read(OUT/"recount-fresh/summary.json")["by_group"]
    assert sum(v["input_tokens"] for v in actual.values())==total["input_tokens"]
    assert sum(v["output_tokens"] for v in actual.values())==total["output_tokens"]
    assert sum(v["n"] for v in actual.values())==total["calls"]
    front=current["control"]["parts"]["intent"]
    typed=current["control"]["parts"]["edit"]
    written={"typed_v1":typed,"diary_v1":subtotal(current["writer"],current["edits"]),
             "lightmem":writer("lightmem")["logical"],"lightmem_covered":writer("lightmem-covered")["logical"]}
    assert front["calls"]==600 and typed["calls"]==248 and current["writer"]["calls"]==1490
    estimates={}
    for name in ARMS:
        w=written[name]
        selection=current["read"]["parts"][name]
        assert selection["calls"]==600 and selection["input_tokens"]==scores["arms"][name]["inputs"]
        assert selection["output_tokens"]==scores["arms"][name]["outputs"]
        estimates[name]=dict(writer=w,intent=front,selection=selection,overall=subtotal(w,front,selection),
                hits=scores["arms"][name]["exact_memory"],evidence_tokens=scores["arms"][name]["evidence_tokens"],
                invalid=scores["arms"][name]["invalid"])
    for name in ("typed_v1","diary_v1"):
        estimates[name+"_native"]=dict(writer=written[name],intent=front,selection=subtotal(),
           overall=subtotal(written[name],front),hits=scores["plans"][name]["correct"])
    old=prior["v1_evidence"]["total"]
    lm=estimates["lightmem"]["overall"]["total_tokens"]
    ratios={}
    for name in ["typed_v1","diary_v1"]:
        z=estimates[name]
        ratios[name]=dict(saving_vs_original_lm=1-z["overall"]["total_tokens"]/lm,
             writer_saving_vs_original_lm=1-z["writer"]["total_tokens"]/written["lightmem"]["total_tokens"],
             vs_prior_v1_tokens=z["overall"]["total_tokens"]-old["total_tokens"])
    snapshots={}
    for p in (OUT/"snapshots").glob("*.jsonl"):
        src=OUT/p.name.split("-")[0]/"raw.jsonl"
        assert src.read_bytes().startswith(p.read_bytes()),p
        snapshots[p.name]=sha(p)
    vector={p.name:trace(p) for p in [DENSE,OLD_DENSE]}
    timings=read(OUT/"index-times.json")
    receipt(OUT/"account.json",dict(done=now(),seconds=perf_counter()-t,source=sha(Path(__file__)),
      raw=current,inference=total,dense=vector,shared=estimates,relative=ratios,
      build_sql_seconds={a:sum(z["sqlite_seconds"] for z in timings if z["arm"]==a) for a in ["typed_v1","diary_v1"]},
      prompt_identical=sha(TYPED/"jobs.json")==sha(RUN/"independent-front/jobs.json"),
      vectors_identical=sha(OLD_DENSE/"vectors.npz")==sha(RUN/"independent/vectors.npz"),
      extraction=compare_extraction(),snapshots=snapshots,previous=old,api_cny=0,
      note="Rows in shared count 600 intent calls per method and the full logical cost of its writer and selection. "
           "Only physical new calls count toward inference. Previous LightMem write and retrieval receipts reused. "
           "Replayed V1 typed and reconstructed journal separately. Worker OOM before answers is recorded. "
           "GPU time is not a monetary fee. Embedding tokens separate. No API billing."))
    print("physical",total)
    for name,z in estimates.items():
        print(name,z["hits"],z["writer"]["total_tokens"],z["selection"]["total_tokens"],z["overall"]["total_tokens"])
    print(ratios)


if __name__=="__main__":
    assert __debug__
    main()
