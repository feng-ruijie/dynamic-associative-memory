"""Register the new format-aware regression without modifying previously sealed artifacts."""
from __future__ import annotations
from pathlib import Path
import csv,io,json,re
from time import perf_counter

from scripts.v1_study.common import ROOT,RUN,EXP,read,files,sha,now,receipt
from .prepare import OUT,PREVIOUS,FRONT,SELECT,VECTORS,validate,HERE
from .release import DEST,WHEEL

PRE=ROOT/"runs/diary-bridge-20261217"
INDEX=EXP.parent/"current-results.json"
RESULT=EXP/"agent-v1-diary-bridge-20261217.json"


def csv_file(path,rows):
    buf=io.StringIO(newline="")
    w=csv.DictWriter(buf,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path.write_bytes(buf.getvalue().encode("utf-8-sig"))


def publish():
    t=perf_counter()
    policy=validate()
    info=read(OUT/"report.json")
    stats=info["metrics"]
    before=read(PREVIOUS/"scores.json")
    old=read(PREVIOUS/"account.json")
    lineage=read(OUT/"lineage.json")
    money=info["costs"]
    recount=read(OUT/"recount.json")["counts"]
    assert money["overall"]["input_tokens"]==recount["verified_input"]
    assert money["overall"]["output_tokens"]==recount["verified_output"]
    assert money["overall"]["calls"]==recount["records"]
    assert info["scored"]==sha(OUT/"scores.json")
    wheel=read(OUT/"wheel.json")
    assert wheel["wheel"]==sha(DEST/WHEEL)
    test=read(OUT/"tests.json")
    assert test["errors"]==test["failed"]==test["skipped"]==0
    old_options=read(RUN/"matched/options.json")
    previous_rows={r["id"]:r for r in read(PREVIOUS/"scored.json")}
    scores=read(OUT/"scores.json")
    short=[]
    for r in scores:
        q=r["id"]
        picks={k:next((letter for letter,v in old_options[q].items() if v==z["choice"]),"INVALID")
             for k,z in previous_rows[q]["results"].items()}
        short.append(dict(id=q,case=r["case"],kind=r["kind"],target=r["expected_letter"],
                source_v1=r["predicted_letter"] or "INVALID",**picks,native_correct=int(r["plan_correct"])))
    assert len({r["id"] for r in short})==len(short)==600
    csv_file(DEST/"choices.csv",short)
    names={"source_v1":"修复后，导入项目日记","diary_v1":"修复前，4B 整段抽取",
           "typed_v1":"宿主直接提供结构化事件","lightmem":"LightMem 原分段","lightmem_covered":"LightMem 补齐分段"}
    table=[]
    rows=[]
    for k,name in names.items():
        v=money if k=="source_v1" else old["shared"][k]
        all_=v["overall"]
        n=info["groups"]["all"]["choices"][k]
        a=info["groups"]["resolvable"]["choices"][k]
        unknown=info["groups"]["uncertain"]["choices"][k]
        assert a+unknown==n
        rows.append(dict(method=k,tasks=600,choice_hits=n,choice_pct=round(n/6,4),answerable_hits=a,
              appropriate_clarifications=unknown,build_tokens=v["writer"]["total_tokens"],input_tokens=all_["input_tokens"],
              output_tokens=all_["output_tokens"],total_tokens=all_["total_tokens"],fresh=int(k=="source_v1")))
        table.append(f"|{name}|{n}/600|{n/6:.2f}%|{a}/500|{unknown}/100|{v['writer']['total_tokens']:,}|{all_['total_tokens']:,}|")
    csv_file(DEST/"results.csv",rows)
    event_labels={"register":"任务登记","resource":"材料登记","choice":"采纳","link":"联用关系",
                  "set_default":"默认参数","run":"运行状态","repair":"修复回执","scope":"偏好原话"}
    inventory=[]
    for k,desc in event_labels.items():
        inventory.append(f"|{desc}|{info['expected'][k]:,}|{old['extraction'][k]['matched']:,}|{info['matched'][k]:,}|")
    report=info["groups"]
    timing=info["timing"]["timing"]
    before_writer=old["shared"]["diary_v1"]["writer"]["total_tokens"]
    metric=info["compared_to"]["diary_v1"]
    text=f"""# 修复项目日记的任务登记与关联写入

**{info['done'][:10]} 复核**　[四组对照及本次结果](results.csv)　[逐题选择](choices.csv)　[安装与用法](../../scripts/diary_bridge/README.md)　[修复前的失败记录](../diary-replay/report.md)

## 修复结果

100 段历史中无法登记任何任务的数量从 96 降至 {stats['no_task']}，提交空证据的查询从 233 降至 {stats['no_evidence']}。使用修复版导入器重建后，{lineage['days']:,} 个活动日的日记都能逐字还原。新的证据与候选可仅凭导入记录和当前问题重建，{lineage['independently_reconstructed_prompts']} 份提示均通过复核。

**使用范围**　这是针对中英文 Agent 项目日志格式的导入器。原文已经明确给出了任务编号、工具名、配置对象、行为标签及关联方向。程序直接读取这些字段，语言模型判断偏好和当前请求的含义。格式不符时拒绝写入并报告位置。不能据此认定能从任意自由聊天恢复同样的关系。

## 同一个 4B 读取器的选择结果

|输入和方法|正确|正确率|有明确答案|应当追问|4B 建库 token|4B 总 token|
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

新条件比旧日记转换器多答对 {metric['wins']-metric['losses']} 题。其中 {metric['wins']} 题由错转对，{metric['losses']} 题由对转错。每题一次选择，严格核对任务、整套材料或明确追问。无效输出计错。主表只有第一行是本次新运行，其余均来自 12 月 16 日晚的同题复跑。每组都使用同样的候选和证据预算，最多 12 条、1,536 个证据 token。LightMem 自行从日记抽取，本方法利用了已知的日志语法。此对照不能隔离动态关联算法自身的贡献。

### 600 份原生计划

原生规划直接读状态、判断是否追问、组装参数。完整计划正确数从 {before['plans']['diary_v1']['correct']} 恢复到 **{stats['plans_correct']}/600**，其中明确目标 {report['resolvable']['native']}/500，必要追问 {report['uncertain']['native']}/100。错误判断 {stats['wrong']} 次，多余追问 {stats['extra']} 次。与宿主直接提供事件的版本有 {stats['same_plan']}/600 份计划完全一致。

原生规划和统一选项读取是两个指标。统一读取时，给模型的 {stats['same_as_typed']}/600 份提示与结构化条件相同。不同推理批次即使设置为贪心，也应报告实际首轮输出。统一读取在需要追问时答对 {report['uncertain']['choices']['source_v1']}/100，保留状态规划层仍然重要。

## 确认数据没有悄悄丢失

|记录类型|原始数量|旧适配器完整匹配|新导入器完整匹配|
|---|---:|---:|---:|
{chr(10).join(inventory)}

核验维度为项目、日期、出现次序及原文可见字段。事件 ID 和日内毫秒从来源键与出现顺序重建，无法从日记得知的原始日内时刻不计分。偏好含义单独交给模型分类，正确 {stats['scope_effect_matched']}/248。核对时保留了同一天的重复行为。原始结构化事件只用于离线复核，写入端只收到日期与日记正文。宿主提供项目归属和当前请求的界面信息。

原适配器让 4B 重写每个 JSON 配置。配置常被写成字符串，导致任务登记失败，后续选择也失去有效引用。新导入器按字段类型读取配置和关联，使用稳定来源键、不可变内容摘要和事务写入。无效记录不再被悄悄跳过，不能识别的输入会使本批回滚。

## 实验成本与局限

- 使用已见的 50 对模拟项目和 600 个请求。开发样例来自两个相关版本共 5,300 条事件。第一次正式导入在启动模型前识别到 18 处多句英文偏好边界问题，统一修正分句规则并用新目录全量重建。没有根据答案更改记录。这是格式兼容回归测试，不能充当新的独立评测。
- 远端 {info['front']['parts']['intent']['calls']} 次当前意图、{info['front']['parts']['edit']['calls']} 次偏好解释及 {reads_count(info)} 次共同读取均重新推理。Qwen3.5-4B BF16 在 K500SM_AI 上使用贪心、关闭思考，上下文 16,384，预留 2,048 个输出 token。首轮输入 {recount['verified_input']:,}、输出 {recount['verified_output']:,}，共 {money['overall']['total_tokens']:,} 个，触顶 {recount['caps']} 次，无效选项 {stats['invalid_choice']} 份。逐条重建聊天模板并核验输入长度和原答解码。未使用付费 API，硬件租金未知。
- 同样从项目日记开始，4B 建库输入与输出从 {before_writer:,} 降到 {money['writer']['total_tokens']:,}，因为不再让模型重写所有已明确的字段。原生规划不需要最终选项读取，使用 {money['native']['total_tokens']:,} 个 4B token。Qwen3-Embedding-0.6B 编码输入另计 {info['vector']['input_tokens']:,} 个 token。
- 日记解析及输入准备 {read(OUT/'import.json')['seconds']:.2f} 秒，写入 SQLite 合计 {timing['commit_seconds']:.2f} 秒，意图与偏好合批 {info['front']['wall_seconds']:.1f} 秒，向量编码含加载 {info['vector']['seconds']:.1f} 秒，统一读取含加载 {info['reader']['wall_seconds']:.1f} 秒。各环节独立计时，未将模型时间混入 SQL 写入时间。{test['passed']} 项测试通过，安装包已在隔离目录验证。

[完整统计](../../runs/diary-bridge-20261217-r2/report.json)　[逐条校验](../../runs/diary-bridge-20261217-r2/event-check.json)　[原生决策](../../runs/diary-bridge-20261217-r2/plans.json)　[未修改的首轮回答](../../runs/diary-bridge-20261217-r2/select/raw.jsonl)
"""
    for link in re.findall(r"\]\(([^)]+)\)",text):
        assert (DEST/link).is_file(),link
    (DEST/"report.md").write_text(text,encoding="utf8",newline="\n")
    archive(info,policy,rows,stats,test,wheel,t)


def reads_count(info):
    return info["reader"]["calls"]


def archive(info,policy,rows,stats,test,wheel,t):
    all_files=[p for d in (HERE,OUT,PRE,DEST) for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    all_files.extend(ROOT/z for z in policy["frozen"])
    all_files.extend(ROOT/z for z in wheel["source"])
    message=(f"中英文项目日记导入修复。任务登记全部失败的历史由 96 降至 {stats['no_task']}，"
             f"空证据由 233 降到 {stats['no_evidence']}。同一 4B 读取器从 71 到 {stats['correct']}/600。"
             f"原生完整计划 {stats['plans_correct']}/600。已见题单格式回归，不能外推至任意自由文本。")
    data=dict(scope=message,done=now(),seconds=perf_counter()-t,status="complete",
             raw=OUT.relative_to(ROOT).as_posix(),policy=policy,metrics=info,previous=rows,tests=test,
             development=read(OUT/"dev-report.json"),lineage=read(OUT/"lineage.json"),recount=read(OUT/"recount.json"),
             preflight_error=read(PRE/"failure.json"),artifacts=files(all_files))
    receipt(RESULT,data)
    record=dict(name="项目日记导入修复 / 同源回归",scope=message,path=RESULT.relative_to(ROOT).as_posix(),
                sha256=sha(RESULT),hash_field="artifacts")
    index=read(INDEX)
    index["records"]=[record,*[x for x in index["records"] if x["path"]!=record["path"]]]
    index["as_of"]=now()[:10]
    temp=INDEX.with_suffix(".bridge.tmp")
    with temp.open("x",encoding="utf8",newline="\n") as f:
        json.dump(index,f,ensure_ascii=False,indent=2)
        f.write("\n")
    assert read(temp)==index
    temp.replace(INDEX)
    print(message,len(data["artifacts"]),record["sha256"])


if __name__=="__main__":
    assert __debug__
    publish()
