"""Only enumerated, rechecked fields may enter the public tables. Reject every other claim by default."""
from __future__ import annotations

from collections import Counter
from math import isclose
from time import perf_counter
from pathlib import Path
from scripts.v1_study.common import ROOT,read,sha,files,now,receipt,save
from .trial import WORK,PUBLIC
from .ledger import registry,costs,write_csv,get,OLD,SNAP

RETAIN={"R05","R06"}
LIMITED={"R01","R35","R43","R55","R58","R68"}
LEVELS={
    "R01":"按已知格式导入后逐日复原、逐题重建，只接受格式兼容及用量。",
    "R05":"重建 600 份模拟输入，核对 25 组决策，重新执行 6 种策略，只接受冻结主比较。",
    "R06":"从 24 个项目提交重建特征，逐位置检查历史权限，复算预定方法全部前三名。",
    "R35":"核对用户与仓库隔离，重建 42,186 份输入及预测，只取末次任务首选。",
    "R43":"重新执行 455 次工具排序，复核会话与来源无交集。",
    "R55":"核对原题、首轮回答、5,858 份回执和匿名判分，离线重算原作者 F1。",
    "R58":"逐题关联题单、回答、证据和机器评分，保留半分。没有人工复核。",
    "R68":"按来源 ID 重算各题召回并核对两种预算。只用等权总体。"
}
ADDITIONAL={"R02":"逐题重新解析全部 2,400 份回答，只作错误追溯。","R04":"逐题复算 4,800 个选项并核对公共提示后缀。",
            "R34":"复算首选数并检查 241 个与早期评测重合的访问者。",
            "R41":"复核 726 个检索条件、判分与题面交集，不进入主表。",
            "R62":"由固定评分器复核 360 份历史答案，未合入其他题单。"}


def verify_files(rows):
    digests={}
    for i,r in enumerate(rows):
        assert sha(ROOT/r["source"])==r["sha256"]
        if i<len(OLD):
            link=OLD[i].get("hash_field")
            if link:
                for item,h in get(i)[link].items():
                    p=(ROOT/item).resolve()
                    assert p.is_relative_to(ROOT) and p.is_file()
                    if item not in digests:
                        digests[item]=sha(p)
                    assert digests[item]==h,item
        r["audit"]=LEVELS.get(r["code"],ADDITIONAL.get(r["code"],
            "审阅用途、协议或状态和来源凭据。未重算全部原答，不提供成绩。"))
    return len(digests)


def main():
    start=perf_counter()
    PUBLIC.mkdir(exist_ok=True,parents=True)
    catalog=registry()
    assert {r["code"] for r in catalog if r["use"]=="保留"}==RETAIN
    assert {r["code"] for r in catalog if r["use"]=="限定"}==LIMITED
    hashes=verify_files(catalog)
    write_csv(PUBLIC/"catalog.csv",catalog)
    cost=costs()
    rows=[]
    def put(src,metric,n,dataset,system,value,what,unit="%",hits=None):
        assert src in RETAIN|LIMITED
        if hits is not None:
            assert isclose(100*hits/n,value,abs_tol=1e-8)
        rows.append(dict(code=src,level="保留" if src in RETAIN else "限定",task=dataset,endpoint=metric,n=n,
                 method=system,hits="" if hits is None else hits,score=round(value,6),unit=unit,restriction=what))
    check=lambda k:read(WORK/(k+".json"))["result"]
    seen=read(WORK/"public-seen.json")
    new=read(WORK/"public-new.json")
    cold=check("new_files")
    assert (seen["n"],new["n"])==(24398,6938)
    assert new["reappeared"]==cold["reappeared"]==76
    for report,task in ((seen,"公开仓库，已见线索"),(new,"公开仓库，新增路径")):
        for label,v in report["macro"].items():
            put("R06","项目等权 Hit@3",report["visible"],task,label,v,"24 个项目。仅有已知搭档的提交，历史活动窗口 512 次。")
    for label,v in cold["macro"].items():
        put("R06","项目等权 Hit@3",cold["retained"],"新增路径，排除此前变更中已见名称",label,v,
             "事后严格性复核，不能判断窗口之前的完整生命周期。")
    v1=read(WORK/"v1-audit.json")
    native=get(4)
    for name in ["v1","decay"]:
        m=native["metrics"]["methods"][name]
        assert v1["served"][name]==m["correct"]==v1["plans"][name]
        assert m["correct"]+m["extra"]+m["wrong"]==600
        put("R05","完整计划正确率",600,"模拟接续",name,100*m["accuracy"],
            "50 个项目聚类，100 道应该追问，500 道有模拟目标。不能解释为真实用户准确率。",hits=m["correct"])
    fixed=get(0)
    assert fixed["metrics"]["metrics"]["same_plan"]==600 and v1["served"]["v1"]==fixed["metrics"]["metrics"]["plans_correct"]
    assert fixed["lineage"]["days"]==1490 and fixed["lineage"]["independently_reconstructed_prompts"]==600
    assert sum(fixed["metrics"]["matched"].values())==sum(fixed["metrics"]["expected"].values())==12568
    assert fixed["recount"]["counts"]["records"]==1448
    put("R01","日志原文和日期可还原率",1490,"工程回归","显式字段解析",100,"固定中英文序列化格式，已见数据。不测自然聊天。",hits=1490)
    log=check("actors")
    for k in ("frequency","dynamic"):
        x=log["terminal_correct"][k]
        put("R35","已知任务首选",log["terminal"],"AgentLogs 工作区末次请求",k,x*100/log["terminal"],
            "用户和仓库隔离。含自动化事件，任务已有历史。",hits=x)
    test=check("workflows")
    for k in ("content","dynamic"):
        x=test["correct"][k]
        put("R43","工具名 Top-1",test["n"],"公开工具接续",k,x*100/test["n"],
            "337 段会话，模拟中断，闭集，不测实际执行。",hits=x)
    flash=read(WORK/"flash.json")
    for k,x in flash["scores"].items():
        put("R55","匿名语义正确率",96,"LoCoMo 三对话",k,x["semantic_pct"],
            "Flash 自身判分，各自提示和上下文，项目为静态版。不证明动态机制。",hits=x["correct"])
        put("R55","LoCoMo F1",96,"LoCoMo 三对话",k,x["locomo_f1"],"同题原作者 F1，与语义准确率分列。","分")
    conf=check("conflict")
    assert conf["n"]==120 and conf["partial"]==20
    put("R58","三类型宏平均 AA",120,"MemConflict","LightMem",100*conf["macro"],"仅单系统，机器判分含半分，未经人工复核。")
    chinese=check("chinese")
    for k in ("static","dynamic"):
        put("R68","证据召回率",36,"中文受控检索",k,chinese["summary"][k],
            "36 问各 6 次条件，不能当 216 道独立题。只用 128 token 预算。")
    assert {r["code"] for r in rows}==LIMITED|RETAIN
    assert Counter(r["code"] for r in rows)=={"R06":6,"R05":2,"R01":1,"R35":2,"R43":2,"R55":6,"R58":1,"R68":2}
    extra=read(WORK/"supplement.json")["results"]
    replay=read(WORK/"v1-audit.json")["choices"]
    def topic(code,endpoint,n,dataset,method,hits,reason,percent=None,unit="%"):
        assert (code in ("R01","R05") or catalog[int(code[1:])-1]["use"]=="专题")
        assert 0<=hits<=n if hits is not None else percent is not None
        value=100*hits/n if percent is None else percent
        rows.append(dict(code=code,level="专题",task=dataset,endpoint=endpoint,n=n,
                method=method,hits=hits if hits is not None else "",score=round(value,6),unit=unit,restriction=reason))
    for version,arm,code,name in [("bridge","source_v1","R01","已知格式导入"),
            ("replay","typed_v1","R02","结构化 V1"),("replay","lightmem","R02","LightMem 原分段"),
            ("replay","lightmem_covered","R02","LightMem 补齐分段")]:
        topic(code,"选项正确率",600,"已见日记回归",name,replay[version][arm]["hits"],
              "相同问题和读取器，导入器利用了固定语法。原生完整计划另评。")
    for arm in ("lightmem","lightmem_covered","v1_evidence","semantic_evidence","full_journal"):
        topic("R04","选项正确率",600,"首轮证据对照",arm,replay["matched"][arm]["hits"],
              "首轮结构化事件与日记输入不同，限读者和证据诊断。不可混入复跑。")
    for field in ("earlier","json"):
        topic("R07","完整计划正确率",768,"意图提示回归",field,extra["intent/"+field]["plan"],"旧题重测，只比较提示改动。")
    for field in ("single_read","joint_read","full_codes_strict","single_codes_strict"):
        topic("R16","指令执行选择",1728,"四时点回放",field,extra["scope/"+field],"432 段历史每段问四次。")
    for field in ("adaptive_daily","decay_daily"):
        topic("R22","三项材料全命中",384,"三跳同规则复核",field,extra["three/"+field],"两边均合并同日重复。")
    for field in ("joint","local"):
        topic("R26","三项材料全命中",768,"多材料回放",field,extra["bundle/"+field+"/retrieved"],"固定三条材料。")
    for field in ("dynamic","fixed","adaptive"):
        topic("R34","任务首选",5511,"新工作区",field,check("actors")["reserve_hits"][field],"部分用户曾经出现。")
    for field in ("static","paired"):
        for j,e in enumerate(("原提示","严格复核")):
            topic("R41",e,121,"MemoryBench 两部剧",field,check("trace")["hit"][field][j],
                 "题面允许复现。不能据此宣称未见问题泛化。")
    for field in ("bare","combined"):
        topic("R56","来源召回",91,"LoCoMo 历史反馈",field,None,"只有 91 条标注可用。",extra["cocite/"+field+"/recall"])
        topic("R56","LoCoMo F1",96,"LoCoMo 历史反馈",field,None,"4B 严格解析。",extra["cocite/"+field+"/f1"],"分")
    assert "Rescored every archived answer" in (WORK/"retrospective-locomo.log").read_text("utf8")
    for field,v in get(61)["overall"].items():
        topic("R62","A-MEM 作者 F1",120,"LoCoMo 早期对照",field,None,"含对抗题，不能与 LoCoMo F1 合表。",v["all_f1"],"分")
    write_csv(PUBLIC/"validated.csv",rows)
    counts=Counter(r["use"] for r in catalog)
    study=dict(done=now(),seconds=perf_counter()-start,source=sha(WORK/"source-snapshot.json"),
                registry=counts,unique_linked_digests=hashes,stage="verified for stated endpoints only",
                exact=LEVELS,additional=ADDITIONAL,rows=rows,
                comparisons=dict(original=seen["macro"],new=new["macro"],restricted=cold),
                invalidated="Excluded records survive only for diagnosis and provenance. No scores copied from "
                  "quarantined, ungraded, partial or exploratory sources to the report tables.",
                api_cny=0,generated_input=0,generated_output=0)
    receipt(WORK/"final-quality.json",study)
    print(len(rows),counts,hashes)


if __name__=="__main__":
    assert __debug__
    main()
