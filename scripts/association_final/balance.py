"""Extra audit: every target, alternate, and cue must have equal marginal exposure.

No empty support slot. Every block has a singleton and a pair, both orders fixed
for all k within each condition. Under the sole-seed configuration the added
edge between the two partners cannot fire. Check this through the real store.
"""
from __future__ import annotations
import csv,gzip,json
from pathlib import Path
from time import perf_counter
from collections import Counter

from .trial import WORK,Store,Cache,Experiment,setup,catalogs,N,LAYERS,schedule,point,validate
from scripts.v1_study.common import now,receipt,files,encode,sha,read


def schedule_three(order,k,cue,partner,alternate):
    return [ids for j in range(N) for ids in (
        ([alternate],[cue,partner]) if j in order[:k] else ([partner,alternate],[cue]))]


def run():
    begin=perf_counter()
    validate()
    with (WORK/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        lookup={(int(r["cluster"]),r["cue"],r["target"],int(r["k"])):r for r in csv.DictReader(f)}
    out=WORK/"balanced.jsonl.gz"
    assert not out.exists()
    cache=Cache()
    n=Counter()
    largest=0.
    with gzip.open(out,"xt",encoding="utf8",compresslevel=3) as raw:
        for cat in catalogs():
            with Store(":memory:") as db:
                setup(db,cat,cache)
                engine=Experiment(db,cat,cache)
                for i,layer in enumerate(LAYERS):
                    for a in cat["levels"][i]:
                        order=schedule(cat["cluster"],layer,a)
                        for b in cat["levels"][i+1]:
                            c,=[t for t in cat["levels"][i+1] if t!=b]
                            for k in range(N+1):
                                tag=layer+"-"+a+"-"+b+"-"+str(k)
                                engine.initial(tag)
                                slots=schedule_three(order,k,a,b,c)
                                assert len(slots)==20 and Counter(map(len,slots))=={1:N,2:N}
                                assert Counter(x for s in slots for x in s)=={a:N,b:N,c:N}
                                for j,ids in enumerate(slots):
                                    engine.write(tag,ids,j)
                                answer=engine.probe(tag,a)
                                old=lookup[(cat["cluster"],a,b,k)]
                                result=point(answer,b)
                                delta=abs(result["score"]-float(old["dynamic_score"]))
                                largest=max(delta,largest)
                                assert result["rank"]==int(old["dynamic_rank"]) and delta<1e-11
                                assert result["hit"]==int(old["dynamic_hit"])
                                assert point(answer,c)["hit"]==int(old["other_hit"])
                                n.update(probes=1,commits=len(slots),identical=1)
                                raw.write(encode(dict(project=cat["project"],layer=layer,k=k,cue=a,target=b,
                                    alternate=c,slots=slots,selected=answer["selected_ids"],ranked=answer["ranked"]))+"\n")
    assert n["probes"]==len(lookup)==6600
    receipt(WORK/"balance.json",dict(status="complete",done=now(),seconds=perf_counter()-begin,
          checks=n,max_score_delta=largest,artifacts=files([Path(__file__),out,WORK/"pairs.csv"]),
          design="Supplemental equal-frequency replication. Cue, target and alternate appear ten times each. "
          "Ten nonempty singletons, ten nonempty pairs. At k=0 partner appears with alternate only. "
          "Both positive and opposite outcomes checked against the original experiment.",
          input_tokens=0,output_tokens=0,api_cny=0,generation_calls=0))
    print(n,largest)


if __name__=="__main__":
    assert __debug__
    run()
