"""Controlled changes in co-use frequency and partner identity on fixed cached embeddings."""
from __future__ import annotations

import gzip,json,math,platform,sys
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from random import Random
from time import perf_counter
import numpy as np

from associative_memory.config import Config
from associative_memory.store import Store
from associative_memory.retrieval import Retriever,build_context
from associative_memory.v1 import AgentMemory,Request
from associative_memory.v1.evidence import document
from scripts.v1_study.common import ROOT,RUN,EXP,DAY,CORE,read,save,files,sha,now,key,encode

DIR=Path(__file__).parent
WORK=ROOT/"runs/association-final-20261217"
PUBLIC=ROOT/"output/association-final"
SOURCE=RUN/"independent"
LAYERS=("task_script","script_source","source_preset")
N=10
HORIZON=15
SEED=20261217
CFG=Config(encoder_id="qwen3-embedding:0.6b",seed_k=1,max_selected_nodes=3)
PLANS=("v1","count","decay","binary","path_adaptive")


def lock():
    if (WORK/"design.json").exists():
        raise FileExistsError("Existing study. Use --check to verify or choose an independent directory.")
    WORK.mkdir(parents=True,exist_ok=True)
    src=[Path(__file__),DIR/"summarize.py",*CORE.glob("*.py")]
    src.extend(CORE.parent/(f+".py") for f in ("config","store","embedding","retrieval","memory_path",
          "local_binding","episode_change","context_binding","session_recall","directive_ledger","scope_memory","scoped_planner"))
    src.extend(SOURCE/f for f in ("prefixes.json","texts.json","vectors.npz","vector.done.json","vectors.lock.json"))
    save(WORK/"design.json",dict(registered=now(),input=files(src),seed=SEED,config=CFG.to_dict(),
       cohort="50 catalogues, one per original pair. Keep all 11 catalogue entries, no original choices, "
              "no old links, no answers. Enumerate task-script, script-source and source-preset, "
              "two cues and two possible next items per layer, 600 constructed cue/target probes. "
              "A known cue supplies the exact query. These are repeated measurements, not users.",
       dose="Twenty support slots in ten blocks. Split [target] then [cue] vs an empty slot then "
            "[cue,target]. At all doses both appear ten times. Keep the final co-use fixed whenever "
            "k>0, randomize earlier occupied blocks by seeded nested subsets. All integer k=0..10. "
            "Same seed and candidates, immutable queries. All mirrored targets and zero-use controls retained.",
       score="Primary Hit@3 = target enters the actual three selected records (including cue). Also report "
             "raw additive edge bonus, rank, no-seed negative control, and preference between two eligible "
             "partners. Static = same directory, cosine graph and thresholds without usage feedback. "
             "Meter target inclusion after strengthening the opposite partner on the identical query.",
       transition="Use just the 200 task-script probes. Ten old pair confirmations then 15 new partner "
          "confirmations. Same cue, names, scores and two scripts. Check before each next confirmation. "
          "Track generic raw usage weights, which script outranks the other and selection. Separately use "
          "the V1 API with one required role and the same two alternatives. One receipt per observed day. "
          "Compare V1, count, decay, binary and path_adaptive. Count ties by strict score separately "
          "from any deterministic lexical tie break. No claims on user preferences or unobserved days.",
       intervals="Descriptive paired bootstrap by whole project. 10000 resamples, 95% pointwise, no "
          "population inference or independent-question claim. The last 10 doses are nested. "
          "An exact equality check against an independent closed form is required.",
       origin="Synthetic accepted selections for a mechanism diagnostic. No externally observed success. "
          "Initialize from prior Qwen3-Embedding-0.6B BF16 cache only. No new embedding or answer calls.",
       policy="No changes to project ranking code, no response filtering, no result-based settings."))


def validate():
    doc=read(WORK/"design.json")
    assert all(sha(ROOT/z)==v for z,v in doc["input"].items())
    assert doc["config"]==CFG.to_dict()
    return doc


class Cache:
    model_id="qwen3-embedding:0.6b"

    def __init__(self):
        meta=read(SOURCE/"vector.done.json")
        spec=read(SOURCE/"vectors.lock.json")
        assert spec["input"]==sha(SOURCE/"texts.json") and meta["output"]==sha(SOURCE/"vectors.npz")
        assert spec["source"]==sha(SOURCE/"prefixes.json")
        with np.load(SOURCE/"vectors.npz") as f:
            arr=f["x"].astype(float)
        assert len(arr)==meta["n"] and np.allclose(np.linalg.norm(arr,axis=1),1,atol=1.e-5)
        self.table=dict(zip(read(SOURCE/"texts.json")["texts"],arr,strict=True))

    def encode(self,text):
        return self.table[text.rstrip()]

    def encode_many(self,texts):
        return self.batch(tuple(texts))

    @lru_cache(maxsize=64)
    def batch(self,texts):
        return np.stack([self.encode(text) for text in texts])


def catalogs():
    cases=read(SOURCE/"prefixes.json")
    assert len(cases)==100
    for i in range(0,100,2):
        first,second=cases[i:i+2]
        catalog=lambda c:[e for e in c["events"] if e["kind"] in ("register","resource")]
        rows=catalog(first)
        assert rows==catalog(second) and len(rows)==11
        text={(z.get("task") or z.get("ref")):document(z) for z in rows}
        assert len(text)==len(set(text.values()))==11
        levels=[[r["task"] for r in rows if r["kind"]=="register" and r["roles"]]]+[
            [r["ref"] for r in rows if r.get("role")==role] for role in ("script","source","preset")]
        assert [len(v) for v in levels]==[2,2,2,2]
        yield dict(project=rows[0]["project"],cluster=i//2,language=first["lang"],text=text,levels=levels)


def setup(db,cat,cache):
    ns=cat["project"]
    vec={}
    for k,txt in cat["text"].items():
        db.add_raw(dict(namespace_id=ns,interaction_id="raw/"+k,content=txt,session_id="catalog"))
        db.add_node(dict(namespace_id=ns,memory_id=k,content=txt,source_ids=["raw/"+k]))
        v=cache.encode(txt)
        vec[k]=v/np.linalg.norm(v)
    edges=[]
    for a,b in combinations(sorted(vec),2):
        similarity=float(np.clip(vec[a]@vec[b],-1,1))
        if similarity>=CFG.semantic_threshold:
            edge=dict(namespace_id=ns,node_lo=a,node_hi=b,relation_type="same_event",
                semantic_score=similarity,evidence_ids=["raw/"+a,"raw/"+b])
            db.add_semantic_edge(edge)
            edges.append(edge)
    db.create_run("static",ns,"static",CFG.to_dict())
    return edges


def schedule(cluster,layer,cue):
    earlier=list(range(N-1))
    Random(int(key("block",SEED,cluster,layer,cue),16)).shuffle(earlier)
    return [N-1,*earlier]


def blocks(order,k,cue,target):
    together=set(order[:k])
    return [ids for i in range(N) for ids in (([],[cue,target]) if i in together else ([target],[cue]))]


def expected(slots,a,b):
    # Independent verification for these traces: all studied edges are below their cap.
    indexes=[i for i,ids in enumerate(slots) if a in ids and b in ids]
    assert len(indexes)<=N or len(indexes)<=HORIZON
    weight=0.
    for i in indexes:
        weight+=CFG.learning_rate*CFG.retention**(len(slots)-1-i)
    if len(indexes)>N:
        weight=min(weight,CFG.max_weight)
    return weight


class Experiment:
    def __init__(self,db,cat,cache):
        self.db=db
        self.cat=cat
        self.ns=cat["project"]
        self.ret=Retriever(db,cache,CFG)
        self.nodes={r["memory_id"]:r for r in db.list_nodes(self.ns)}
        self.raw={r["interaction_id"]:r for r in db.list_raw(self.ns)}
        self.context={}
        self.timing=Counter()

    def initial(self,name):
        self.db.create_run(name,self.ns,"dynamic",CFG.to_dict())

    def write(self,name,items,j):
        k=tuple(items)
        if k not in self.context:
            self.context[k]=build_context([self.nodes[i] for i in items],self.raw)
        body,ids=self.context[k]
        event=dict(event_id=f"s{j}",phase="support",query="simulated co-use",pre_step=j,
                   selected_ids=items,candidate_ids=items,context=body,source_ids=ids,
                   feedback_origin="retrieval_simulation")
        reply=self.db.record_event(name,event)
        assert reply["post_step"]==j+1 and reply["activated_ids"]==items

    def probe(self,name,anchor):
        before=self.db.get_run(name)["support_step"]
        x=self.ret.retrieve(name,self.cat["text"][anchor])
        assert x["seeds"]==[anchor] and x["pre_step"]==before==self.db.get_run(name)["support_step"]
        assert len(x["ranked"])==11 and len(x["selected_ids"])==3
        assert all(r["reason"]=="selection_cap" for r in x["skipped"])
        return x


def point(x,who):
    i,z=next((j,r) for j,r in enumerate(x["ranked"],1) if r["memory_id"]==who)
    return dict(rank=i,hit=int(who in x["selected_ids"]),score=z["score"],bonus=CFG.beta_usage*z["usage_score"])


def check_same(baseline,observed):
    assert baseline["candidate_ids"]==observed["candidate_ids"]
    fixed=lambda r:{z["memory_id"]:(z["semantic_score"],z["association_score"]) for z in r["ranked"]}
    assert fixed(baseline)==fixed(observed)


def measured_edges(db,name):
    return {tuple(sorted((v["node_lo"],v["node_hi"]))):v for v in db.list_usage_edges(name)}


def dose(exp,base,fixed,negative,order):
    a,b=base["cue"],base["target"]
    other=base["alternate"]
    start=perf_counter()
    result=[]
    for k in range(N+1):
        name=f"d-{base['id']}-{k}"
        exp.initial(name)
        slots=blocks(order,k,a,b)
        assert len(slots)==2*N and Counter(x for s in slots for x in s)=={a:N,b:N}
        for j,items in enumerate(slots):
            exp.write(name,items,j)
        strong=exp.probe(name,a)
        check_same(fixed,strong)
        if k==0:
            assert fixed["ranked"]==strong["ranked"] and fixed["context"]==strong["context"]
        edges=measured_edges(exp.db,name)
        assert len(edges)==int(k>0)
        edge=edges.get(tuple(sorted([a,b])),{})
        assert edge.get("coactivation_count",0)==k
        w=edge.get("weight",0.)
        assert math.isclose(w,expected(slots,a,b),abs_tol=1e-10)
        value=point(strong,b)
        assert math.isclose(value["score"]-point(fixed,b)["score"],CFG.beta_usage*w,abs_tol=1e-10)
        assert not result or result[-1]["rank"]>=value["rank"]
        assert point(strong,other)["score"]==point(fixed,other)["score"]
        check=None
        if k==N:
            silent=exp.probe(name,base["unrelated"])
            assert silent["ranked"]==negative["ranked"] and silent["selected_ids"]==negative["selected_ids"]
            check=dict(hit=point(silent,b)["hit"],unchanged=True,query=silent["query"],result=silent)
        result.append(dict(dose=k,run=name,events=slots,weight=w,**value,alternative_hit=point(strong,other)["hit"],
                  selected=strong["selected_ids"],control=check,reading=strong))
    exp.timing["dose_seconds"]+=perf_counter()-start
    return result


def switch(exp,base,fixed):
    a,b,c=base["cue"],base["target"],base["alternate"]
    name=f"swap-{base['id']}"
    exp.initial(name)
    start=perf_counter()
    points=[]
    with AgentMemory(":memory:","switch") as api:
        project=base["project"]
        api.remember(project,id="task",time=0,kind="register",task=a,title=exp.cat["text"][a],
                     tool="preview",config={},roles=["script"])
        for k in [b,c]:
            api.remember(project,id="register/"+k,time=0,kind="resource",ref=k,role="script",value=k)
        slots=[]
        for j,partner in enumerate([b]*N+[c]*HORIZON):
            exp.write(name,[a,partner],j)
            slots.append([a,partner])
            api.remember(project,id=f"use-{j}",time=(j+1)*DAY,kind="link",source=a,destination=partner,accepted=True)
            if j+1<N:
                continue
            changed=j+1-N
            result=exp.probe(name,a)
            check_same(fixed,result)
            edges=measured_edges(exp.db,name)
            weights={t:edges.get(tuple(sorted([a,t])),{}).get("weight",0.) for t in (b,c)}
            for t in (b,c):
                assert math.isclose(weights[t],expected(slots,a,t),abs_tol=1e-10)
                assert math.isclose(point(result,t)["score"]-point(fixed,t)["score"],CFG.beta_usage*weights[t],abs_tol=1e-10)
            request=Request(project,(j+1)*DAY+100,text=exp.cat["text"][a],task=a,intent="repeat")
            before=api.journal.db.total_changes
            plans=api.compare(request,policies=PLANS)
            assert api.journal.db.total_changes==before
            v=plans["v1"]
            path=v.diagnostics["path"]
            mass={k:sum(.8**u for u,(_,dest) in enumerate(slots[::-1]) if dest==k) for k in (b,c)}
            share=mass[c]/sum(mass.values())
            assert math.isclose(path["weight"],max(share,1.-share),abs_tol=1e-10)
            assert v.materials.get("script")== (c if share>.5 else b)
            assert plans["decay"].materials==v.materials
            count=plans["count"].diagnostics["path"]
            assert math.isclose(count["weight"],max(N,changed)/(N+changed),abs_tol=1e-10)
            chosen=lambda p:"ask" if p.action=="clarify" else ("new" if p.materials["script"]==c else "old")
            points.append(dict(step=changed,old_w=weights[b],new_w=weights[c],old=point(result,b),new=point(result,c),
                       prioritized=int(point(result,c)["rank"]<point(result,b)["rank"]),new_share=share,
                       count_share=changed/(N+changed),choices={k:chosen(p) for k,p in plans.items()},
                       strict_count=int(changed>N),reading=result,plans={k:p.to_dict() for k,p in plans.items()}))
    exp.timing["switch_seconds"]+=perf_counter()-start
    return dict(events=slots,steps=points)


def execute():
    begin=perf_counter()
    validate()
    assert not (WORK/"complete.json").exists()
    cache=Cache()
    tick=Counter()
    quantity=Counter()
    with gzip.open(WORK/"probes.jsonl.gz","xt",encoding="utf8",compresslevel=3) as raw, (WORK/"run.log").open("x",encoding="utf8") as log:
        for cat in catalogs():
            with Store(":memory:") as db:
                start=perf_counter()
                edges=setup(db,cat,cache)
                run=Experiment(db,cat,cache)
                tick["setup_seconds"]+=perf_counter()-start
                raw.write(encode(dict(type="catalog",catalog=cat,edges=edges))+"\n")
                quantity.update(projects=1,memories=len(cat["text"]),semantic_edges=len(edges))
                for j,layer in enumerate(LAYERS):
                    sources=cat["levels"][j]
                    targets=cat["levels"][j+1]
                    for a in sources:
                        silent=next(k for k in sources if k!=a)
                        fixed=run.probe("static",a)
                        neg=run.probe("static",silent)
                        order=schedule(cat["cluster"],layer,a)
                        for b in targets:
                            other=next(k for k in targets if k!=b)
                            base=dict(id=key(cat["cluster"],a,b),layer=layer,cluster=cat["cluster"],project=cat["project"],
                                  cue=a,target=b,alternate=other,unrelated=silent,lang=cat["language"])
                            record=dict(type="case",case=base,order=order,static=fixed,unrelated_static=neg,
                                       points=dose(run,base,fixed,neg,order))
                            quantity.update(probes=1,dose_points=N+1,unrelated_controls=1)
                            if j==0:
                                record["switch"]=switch(run,base,fixed)
                                quantity.update(reversals=1,reversal_points=HORIZON+1)
                            raw.write(encode(record)+"\n")
                tick.update(run.timing)
                counts=db.conn.execute("select count(*) from retrieval_events").fetchone()[0]
                assert counts==12*(N+1)*2*N+4*(N+HORIZON)
                quantity["support_commits"]+=counts
                msg=encode(dict(at=now(),cluster=cat["cluster"],elapsed=perf_counter()-begin,counts=quantity))
                print(msg,file=log,flush=True)
                if quantity["projects"]%10==0:
                    print(msg,flush=True)
    assert (quantity["probes"],quantity["reversals"])==(600,200)
    save(WORK/"complete.json",dict(done=now(),seconds=perf_counter()-begin,timing=tick,n=quantity,
         environment=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),
         sources=files([WORK/"run.log",WORK/"design.json",WORK/"probes.jsonl.gz"]),
         api_cny=0,model_calls=0,input_tokens=0,output_tokens=0,embedding_calls=0,
         note="CPU only. Cached Qwen3-Embedding-0.6B vectors, no new encoder inference. Support inputs "
              "are controlled interventions. Do not count these measurements as user task accuracy."))


if __name__=="__main__":
    assert __debug__
    if "--lock" in sys.argv:
        lock()
    else:
        execute()
