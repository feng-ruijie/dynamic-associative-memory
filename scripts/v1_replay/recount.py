"""Re-render the remote chat template independently on CPU and verify all incurred token counts."""
from __future__ import annotations

import hashlib,json,os,sys
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter

from scripts.v1_study.common import RUN,now,sha,read,files,save,receipt,verify_reader
from scripts.v1_study.lm_audit import Logs
from .ingest import OUT,verify

LOCAL=OUT/"tokenizer"
HASHES={"chat_template.jinja":"a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
        "tokenizer_config.json":"316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
        "config.json":"ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
        "tokenizer.json":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"}


def reader(p):
    rows,cost=verify_reader(p)
    assert cost["environment"]["tokenizer"]==HASHES["tokenizer.json"]
    jobs=read(p/"jobs.json")
    assignments={r["job"]:r["method"] for r in read(p/"evidence.json")}
    for item in jobs["tasks"]:
        k=item["key"]
        yield assignments[k],k,[dict(role="system",content=jobs["system"]),dict(role="user",content=item["user"])],rows[k]


def lm(p):
    current=Logs(p)
    primary=Logs(RUN/"lightmem") if p.name.endswith("-covered") else None
    for part in current.finished["parts"]:
        slot=part["name"]
        for stage in ("extract","update"):
            records,_=current.verify_calls(slot,stage,primary)
            jobs=current.get(slot+"/"+stage+".requests.json")
            for item in jobs:
                k=item["key"]
                yield stage,k,item["messages"],records[k]


def run(old):
    started=perf_counter()
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    verify()
    for path,digest in HASHES.items():
        assert sha(LOCAL/path)==digest
    import transformers
    assert transformers.__version__==read(RUN/"matched/environment-0.json")["transformers"]
    tok=transformers.AutoTokenizer.from_pretrained(LOCAL,local_files_only=True,padding_side="left")
    root=RUN if old else OUT
    names=("independent-front","matched","lightmem","lightmem-covered") if old else ("writer","control","edits","read")
    groups=defaultdict(Counter)
    detail=[]
    for name in names:
        part=root/name
        iterator=lm(part) if name.startswith("lightmem") else reader(part)
        for method,k,msg,row in iterator:
            prompt=tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=tok(prompt,add_special_tokens=False,truncation=False,padding=False)["input_ids"]
            raw_ids=row["raw_ids"]
            rebuilt=tok.decode(raw_ids,skip_special_tokens=True)
            check=dict(group=name+"/"+method,key=k,input_tokens=len(ids),output_tokens=len(raw_ids),
                   wrong_input=int(len(ids)!=row["input_tokens"]),wrong_output=int(len(raw_ids)!=row["output_tokens"]),
                   wrong_text=int(rebuilt!=row["output"]),normal_end=int(row["finish"]=="eos"),
                   prompt=hashlib.sha256(prompt.encode()).hexdigest())
            detail.append(check)
            groups[check["group"]].update(n=1,**{k:v for k,v in check.items() if isinstance(v,int)})
        print("checked",name,len(detail),flush=True)
    path=OUT/("recount-original" if old else "recount-fresh")
    save(path/"items.json",detail)
    result=dict(done=now(),seconds=perf_counter()-started,script=sha(Path(__file__)),
        tokenizer=HASHES,transformers=transformers.__version__,items=sha(path/"items.json"),by_group=groups,
        total=len(detail),mismatched=sum(bool(z["wrong_input"] or z["wrong_output"] or z["wrong_text"]) for z in detail),
        note="CPU offline tokenizer replay only. Count full rendered prompt, no left padding. Validate each "
             "completion length against raw IDs and exact decode. Covered baseline includes shared replies; "
             "logical rows are not a second billing event. No new tokens generated.",api_cny=0)
    receipt(path/"summary.json",result)
    print(len(detail),result["mismatched"])
    assert result["mismatched"]==0


if __name__=="__main__":
    assert __debug__
    run("--old" in sys.argv)
