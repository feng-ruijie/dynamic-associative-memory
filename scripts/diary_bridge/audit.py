"""Validate evidence lineage, first answers and independent token counts without a second inference."""
from __future__ import annotations
import os,sys
from collections import Counter
from pathlib import Path
from time import perf_counter

from scripts.v1_study.common import RUN,read,sha,files,receipt,save,now,verify_reader
from scripts.v1_study import recall,diary,embedding
from scripts.v1_replay.recount import LOCAL,HASHES,reader
from .prepare import SOURCE,OUT,FRONT,SELECT,VECTORS,validate,PREVIOUS


def check_material():
    t=perf_counter()
    validate()
    docs=read(SOURCE)
    public=read(OUT/"visible.json")
    for world in docs:
        assert public[world["id"]]==[dict(stamp=d["stamp"],content=d["content"]) for d in world["history"]]
    generated={item["key"]:item["user"] for item in read(SELECT/"jobs.json")["tasks"]}
    remap={r["key"]:r for r in read(OUT/"packing.json")}
    seen=set()
    histories=read(VECTORS/"prefixes.json")
    success=0
    for c,world in zip(histories,docs,strict=True):
        assert c["id"]==world["id"]
        rebuilt=diary.history(c)
        # Verify the entire source round-trip after ingestion, excluding upstream event IDs.
        for a,b in zip(rebuilt,world["history"],strict=True):
            assert a["content"]==b["content"] and a["stamp"]==b["stamp"]
            success+=1
        visible=recall.event_cards(c)
        for q in c["queries"]:
            k=q["id"]
            assert k not in seen
            seen.add(k)
            choices=recall.options(c,q)
            packing=remap[k]
            records=recall.pack([visible[x] for x in packing["records"]],bounded=True)
            # Reconstruct both roster and entire prompt solely with imported task records.
            assert records["evidence_tokens"]==packing["tokens"]
            assert recall.question(c,q,records,choices)==generated[packing["job"]]
    assert len(seen)==len(generated)==600 and success==1490
    typed,raw=read(PREVIOUS/"control/jobs.json"),read(FRONT/"jobs.json")
    assert typed["system"]==raw["system"]
    assert [r["user"] for r in raw["tasks"]]==[r["user"] for r in typed["tasks"]]
    orig,_=verify_reader(PREVIOUS/"control")
    fresh,_=verify_reader(FRONT)
    same=sum(orig[u["key"]]["raw_ids"]==fresh[v["key"]]["raw_ids"] for u,v in zip(typed["tasks"],raw["tasks"],strict=True))
    rec=dict(done=now(),seconds=perf_counter()-t,days=success,independently_reconstructed_prompts=len(seen),
       same_front_replies=same,source=files([Path(__file__),SOURCE,VECTORS/"prefixes.json",OUT/"visible.json",
                 SELECT/"jobs.json",FRONT/"jobs.json",OUT/"packing.json"]),
       vector_inputs_same=sha(VECTORS/"texts.json")==sha(PREVIOUS/"control-vectors/texts.json"),
       input_tokens=0,output_tokens=0,api_cny=0)
    receipt(OUT/"lineage.json",rec)
    print(success,len(seen),same)


def recount():
    t=perf_counter()
    validate()
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    import transformers
    assert all(sha(LOCAL/p)==h for p,h in HASHES.items())
    tok=transformers.AutoTokenizer.from_pretrained(LOCAL,local_files_only=True,padding_side="left")
    counts=Counter()
    rows=[]
    for phase in (FRONT,SELECT):
        assert transformers.__version__==read(phase/"environment-0.json")["transformers"]
        for kind,key,msg,r in reader(phase):
            prompt=tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            n=len(tok(prompt,add_special_tokens=False,truncation=False,padding=False)["input_ids"])
            assert n==r["input_tokens"] and len(r["raw_ids"])==r["output_tokens"]
            assert tok.decode(r["raw_ids"],skip_special_tokens=True)==r["output"]
            counts.update(records=1,verified_input=n,verified_output=r["output_tokens"],caps=int(r["finish"]=="length"))
            rows.append(dict(group=kind,job=key,n=n,m=len(r["raw_ids"])))
    save(OUT/"token-items.json",rows)
    receipt(OUT/"recount.json",dict(done=now(),seconds=perf_counter()-t,counts=counts,model_files=HASHES,
          script=sha(Path(__file__)),items=sha(OUT/"token-items.json"),input_tokens=0,output_tokens=0,api_cny=0))
    print(counts)


if __name__=="__main__":
    assert __debug__
    (recount if "--tokens" in sys.argv else check_material)()
