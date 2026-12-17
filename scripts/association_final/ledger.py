"""Separate historical series from archive notes. Verify every source before producing a crosswalk."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import csv,io,json,re
from scripts.v1_study.common import ROOT,EXP,read,sha
from .trial import WORK,PUBLIC
from .dispositions import dispositions

SNAP=read(WORK/"source-snapshot.json")
OLD=SNAP["records"]
assert len(OLD)==71
EXTRA=sorted(SNAP["supplement"])
assert len(EXTRA)==44


def get(i):
    m=OLD[i]
    p=ROOT/m["path"]
    assert sha(p)==m["sha256"],p
    return read(p)


def write_csv(path,rows):
    handle=io.StringIO(newline="")
    writer=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(handle.getvalue().encode("utf-8-sig"))


def category(i):
    if i in [0,1,2,3,4,6,7,8,9,10,11]:return "V1 与端到端"
    if i in [5,14,17,18,19,20]:return "公开仓库"
    if i in [12,13,15,16,26,27,28,29,30,32,45,46,47,48,49]:return "任务、偏好与追问"
    if i in [21,22,23,24,25]:return "多份材料联用"
    if i in [31,33,34,35,36,39,41,42]:return "开发会话与工具"
    if i in [37,38,40,43,44,50,51,52]:return "MemoryBench"
    if i in [53,54,55,56,61,62,63,64]:return "LoCoMo"
    if i in [57,58,59,60,68,70]:return "MemConflict"
    if i in [65,66,67]:return "中文关联"
    return "协议"


SUPP=[
"日记复跑启动快照","LightMem 前 60 段回执","LightMem 原分段建库回执","LightMem 前 36 次抽取",
"A-MEM 输入完整性复核","第二轮研究报告","输出格式诊断","引语规则检查","可用引用反馈机会","引用反馈对照",
"早期收尾复核","冷启动内容边","共改次数旧版图","内容边筛选","DialSim 暂停快照","历史候选回答",
"LightMem 旧 32 题部分判分","旧 32 题阶段速度","旧 32 题进度","LightMem 16,000 输出上限小样","LightMem 写入预检",
"首轮 4B 初次快照","首轮 4B 阶段一","首轮 4B 阶段三","A-MEM 时钟复核","A-MEM 运行剖析","A-MEM 时长观察",
"A-MEM 进度快照","A-MEM 吞吐观察","LoCoMo 费用回查","Flash 96 题前期快照","Flash 96 题后期快照","Flash 估价",
"LoCoMo 机制对照","LoCoMo 机制笔记","MemConflict 写入诊断","MemConflict 费用预估","MemConflict 上游接入",
"MemConflict 读者准备","MemoryBench 数据笔记","首轮研究报告","早期工作区进度","冷启动筛选","重复使用次数审计"]


def registry():
    dispositions_table=dispositions()
    rows=[]
    for i,r in enumerate(OLD):
        payload=get(i)
        arts=payload.get(r.get("hash_field"),{})
        refs=Counter(f.split("/")[1] for f in arts if f.startswith("runs/") and "/" in f)
        hints=["runs/"+name+"/" for name,_ in refs.most_common() if (ROOT/"runs"/name).is_dir()]
        code=f"R{i+1:02d}"
        status,reason=dispositions_table[code]
        rows.append(dict(code=code,group=category(i),use=status,name=r["name"],reason=reason,source=r["path"],
                 raw=hints[0] if hints else "",sha256=r["sha256"],linked=len(arts)))
    for j,(path,title) in enumerate(zip(EXTRA,SUPP,strict=True)):
        assert sha(ROOT/path)==SNAP["supplement"][path]
        code=f"S{j+1:02d}"
        status,reason=dispositions_table[code]
        rows.append(dict(code=code,group="补充档案",use=status,name=title,reason=reason,
                    source=path,raw="",sha256=SNAP["supplement"][path],linked=""))
    assert len({r["source"] for r in rows})==115 and {r["code"] for r in rows}==set(dispositions_table)
    write_csv(PUBLIC/"catalog.csv",rows)
    return rows


def costs():
    history=get(54)["costs"]["by_method_stage"]
    rows=[]
    def add(name,src,kind,inp,out,money,n,reason):
        rows.append(dict(item=name,record=src,basis=kind,calls=n,input_tokens=inp,output_tokens=out,
                         total_tokens=inp+out,api_cny=money,note=reason))
    for method,name in [("project","项目静态版"),("lightmem","LightMem"),("amem","A-MEM")]:
        for task,lab in [("build","写入"),("qa","回答")]:
            part=history[method+"/"+task]
            add("LoCoMo 96 "+name+" "+lab,"R55","历史 API 回执，金额估算",part["input_tokens"],part["output_tokens"],
                part["estimated_cny"],part["calls"],"Flash，含缓存。不含向量和硬件。")
    part=history["judge/judge"]
    add("LoCoMo 96 共同判分","R55","历史 API 回执，金额估算",part["input_tokens"],part["output_tokens"],
                part["estimated_cny"],part["calls"],"同模型匿名判分，重复输入仍按实际回执记入。")
    assert sum(x["total_tokens"] for x in rows)==get(54)["costs"]["total"]["total_tokens"]
    add("本轮专项实验与离线复核","本轮","仅 CPU 读缓存",0,0,0,0,"无新编码和生成，0 元仅为 API 账单。")
    info=get(0)["metrics"]["costs"]
    for phase,label in [("writer","写入"),("intent","意图"),("reader","共同读取")]:
        x=info[phase]
        add("固定格式导入 "+label,"R01","600 题新运行",x["input_tokens"],x["output_tokens"],0,x["calls"],
            "前两项合计为原生流程，第三项单独做选项读取。向量编码另计。")
    write_csv(PUBLIC/"costs.csv",rows)
    return rows
