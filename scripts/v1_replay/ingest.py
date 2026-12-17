"""Write-first replay. Only the previously delivered diary date and content enter the writer."""
from __future__ import annotations
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
from random import Random
import json
from collections import Counter

from scripts.v1_study.common import (ROOT,RUN,READER,CORE,SRC,sha,read,save,now,receipt,encode,
                                      files,key,verify_reader,prepare_jobs)
from scripts.v1_study import freeze
from associative_memory.v1.journal import Snapshot,identity

HERE=Path(__file__).parent
OUT=ROOT/"runs/agent-memory-replay-20261216"
DIARIES=RUN/"lightmem/diaries.json"
WRITER=OUT/"writer"
ARMS=("diary_v1","typed_v1","lightmem","lightmem_covered")

PROMPT="""你是项目日记的记忆写入器。只读取当前这一天的记录，逐项忠实抽取，不预测未来。输出 JSON Lines，每个事件独占一行 JSON 数组，按出现顺序排列。保留原文的中英文、人名、大小写与编号。禁止解释、标题、代码块及空行。只输出实际出现的事件，不补缺失项，不重复输出。
使用以下数组格式，括号里的文字表示字段含义。
["T","任务编号","完整任务标题","工具名",配置对象,角色数组]  登记任务，角色如 ["script","source","preset"]，没有为 []。
["R","角色","材料编号","材料值"]  独立登记的材料。等号左边是编号，右边是值。
["C","页面","标签","任务编号"]  已采用的任务。每个 page [tag] → task 单独输出，标签不含方括号。
["O","页面","标签","任务编号"]  仅本次试用的页面任务。
["L","来源编号","目标编号"]  已确认的配套关系，每个箭头单独输出，严格保留方向。
["P","页面","任务编号","完整偏好原话"]  设置、撤销、临时或不明确的偏好，逐字保留指令本身，去掉前面的页面和任务编号。
["D","任务编号",配置对象]  set_default。
["F","任务编号","运行编号","错误类型",本次参数对象]  failed，参数未给出时用 {}。
["A","任务编号","运行编号"]  running。
["H","任务编号","运行编号",配置对象]  repair。
逐项转换一次，最后一项后立即结束。"""


def unique_fields(pairs):
    v=dict(pairs)
    if len(v)!=len(pairs):
        raise ValueError("duplicate key")
    return v


def decode(line):
    v=json.loads(line,object_pairs_hook=unique_fields)
    if not isinstance(v,list) or not v or not isinstance(v[0],str):
        raise ValueError("need an event array")
    k,*a=v
    sizes={"T":5,"R":3,"C":3,"O":3,"L":2,"P":3,"D":2,"F":4,"A":2,"H":3}
    if k not in sizes or len(a)!=sizes[k]:
        raise ValueError("wrong columns")
    if k=="T":
        task,title,tool,config,roles=a
        return dict(kind="register",task=task,title=title,tool=tool,config=config,roles=roles)
    if k=="R":
        role,ref,value=a
        return dict(kind="resource",ref=ref,role=role,value=value,title=ref)
    if k in ("C","O"):
        view,tag,task=a
        return dict(kind="choice",task=task,view=identity(view),context=identity(tag),accepted=True,
                    **({"once":True} if k=="O" else {}))
    if k=="L":
        return dict(kind="link",source=a[0],destination=a[1],accepted=True)
    if k=="P":
        return dict(kind="scope",view=identity(a[0]),task=identity(a[1]),text=identity(a[2]))
    if k=="D":
        return dict(kind="set_default",task=a[0],patch=a[1])
    if k=="F":
        if type(a[3])!=dict:
            raise ValueError("invalid override")
        return dict(kind="run",task=a[0],run_id=a[1],status="failed",once=True,error=a[2],override=a[3])
    if k=="A":
        return dict(kind="run",task=a[0],run_id=a[1],status="running")
    return dict(kind="repair",task=a[0],run_id=a[1],patch=a[2])


def verify():
    freeze.verify()
    policy=read(OUT/"policy.json")
    assert all(sha(ROOT/file)==v for file,v in policy["frozen"].items())
    return policy


def plan():
    t=perf_counter()
    freeze.verify()
    assert sha(DIARIES)==sha(RUN/"lightmem-covered/diaries.json")
    assert not OUT.exists()
    logs=read(DIARIES)
    tasks,ref=[],[]
    for c in logs:
        for i,day in enumerate(c["history"]):
            task=key("read_day",c["id"],i)
            tasks.append(dict(key=task,user=day["stamp"]+"\n"+day["content"]))
            ref.append(dict(job=task,case=c["id"],day=i,stamp=day["stamp"],method="day"))
    assert len(logs)==100 and len(tasks)==1490
    policy=dict(registered=now(),status="frozen before fresh inference",prior=sha(RUN/"protocol.json"),
       frozen=files([DIARIES,RUN/"lightmem-covered/diaries.json",RUN/"lightmem/found.json",
               RUN/"lightmem-covered/found.json",RUN/"matched/options.json",RUN/"independent-front/jobs.json",
               RUN/"independent-front/evidence.json",RUN/"matched/jobs.json",RUN/"matched/evidence.json",
               READER,Path(__file__),SRC/"recall.py",SRC/"native.py",SRC/"measures.py",SRC/"vectors.py",
               SRC/"frontend.py",SRC/"embedding.py",SRC/"external.py"]),
       arms=ARMS,holdout=False,model="Qwen3.5-4B BF16 greedy, no thinking, local, no API",
       sample="Same 600 requests from 100 histories in the already observed simulated AgentOS test.",
       main="Fresh V1 from the exact chronological daily text presented to LightMem vs fresh read of original "
            "LightMem retrieved records. Secondary comparison to covered LightMem. Same choice prompt, order of "
            "options, strict one pick, 12 whole records, 1536 evidence tokens. Use paired cluster resampling.",
       ingestion="One separate writer call on every day without IDs of source events or future questions. "
            "No use of original events to write, repair, or retrieve in the diary arm. JSON Lines parsed strictly. "
            "Unfinished day contributes zero events. Malformed or invalid lines recorded and dropped independently. "
            "No recovering omitted tasks, links, or roles. Missing explicit task supplies no role evidence. "
            "Re-interpret extracted preference text with original four-class study's separate preference prompt. "
            "Use unchanged V1 retrieval on the inferred history and original Qwen embedding model. "
            "No injection of answer labels, original effects or event IDs. Only client query fields and shared "
            "candidate options are provided at request time. Never feed the resulting plan to the choice reader.",
       repeat="Repeat the complete original 848 intent and scope calls, ranked evidence construction, 600 V1 "
              "reads and native state resolution in a separate control. Intent calls shared between logical arms. "
              "Independently regenerate both LightMem reader arms using archived immutable indexes and retrieval. "
              "Reuse previous LightMem writer receipts; report logical and new physical costs separately.",
       cost="All real input plus generated tokens including end, no padding. Writer limit 16000/context 32768, "
            "other calls 2048/16384. Capped responses retained. No retry of returned answers. "
            "Split only for pre-output OOM. Separate vectors. Same evidence ceiling, no artificial padding.",
       limitation="The project journal is a regular serialization, not free-form user text. The diary adapter "
            "is a new evaluation condition on known data. Do not pool with original results or call it a new test.")
    save(OUT/"policy.json",policy)
    ordered=tasks.copy()
    Random(100641).shuffle(ordered)
    save(WRITER/"jobs.json",dict(system=PROMPT,tasks=ordered))
    save(WRITER/"evidence.json",ref)
    save(WRITER/"setup.json",dict(policy=sha(OUT/"policy.json"),calls=len(tasks),source=sha(DIARIES),
          links=sha(WRITER/"evidence.json"),input=sha(WRITER/"jobs.json"),seconds=perf_counter()-t))
    save(WRITER/"lock.json",dict(registered=now(),jobs=sha(WRITER/"jobs.json"),reader=sha(READER),
          setup=sha(WRITER/"setup.json"),model="Qwen3.5-4B",dtype="bf16",do_sample=False,
          enable_thinking=False,max_new_tokens=16000,context=32768,truncation=False,batch=12,
          n=len(tasks),retries="None on returned outputs. Split only on pre-response OOM."))
    print(sha(OUT/"policy.json"),sha(WRITER/"lock.json"),len(tasks))


def parse():
    t=perf_counter()
    verify()
    rows,cost=verify_reader(WRITER)
    all_rows=read(WRITER/"evidence.json")
    inputs={q["key"]:q["user"] for q in read(WRITER/"jobs.json")["tasks"]}
    logs=read(DIARIES)
    raw_days={(c["id"],i):(d["stamp"],d["content"]) for c in logs for i,d in enumerate(c["history"])}
    assert len(rows)==len(raw_days)==len(all_rows)==1490
    output,exceptions,days={},[],[]
    for r in all_rows:
        date,txt=raw_days[r["case"],r["day"]]
        assert r["stamp"]==date and date+"\n"+txt==inputs[r["job"]]
        ts=int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp()*1000)
        entry=rows[r["job"]]
        start=len(output.setdefault(r["case"],[]))
        if entry["finish"]!="eos":
            exceptions.append(dict(job=r["job"],line=0,reason="unfinished day"))
        else:
            for i,line in enumerate(entry["output"].splitlines(),1):
                if not line.strip():
                    continue
                try:
                    row=decode(line)
                except (TypeError,ValueError,KeyError) as error:
                    exceptions.append(dict(job=r["job"],line=i,reason=str(error)))
                    continue
                output[r["case"]].append(dict(id=f"d{r['day']:02d}-{i:04d}",time=ts+i,**row))
        days.append(dict(**r,events=len(output[r["case"]])-start))
    save(OUT/"parsed.json",output)
    save(OUT/"days.json",days)
    save(OUT/"parse-errors.json",exceptions)
    receipt(OUT/"parsed-summary.json",dict(done=now(),seconds=perf_counter()-t,raw=cost["receipt"]["raw"],
         policy=sha(OUT/"policy.json"),dropped_lines_or_days=len(exceptions),empty_days=sum(not d["events"] for d in days),
         jobs=len(days),kinds=Counter(e["kind"] for c in output.values() for e in c),output=sha(OUT/"parsed.json")))
    print(read(OUT/"parsed-summary.json"))


if __name__=="__main__":
    import sys
    assert __debug__
    (parse if "--parse" in sys.argv else plan)()
