"""Produce a separate dated rerun report and register verifiable receipts without mutating V1."""
from __future__ import annotations
from pathlib import Path
import csv,io,json
from time import perf_counter
from scripts.v1_study.common import ROOT,RUN,EXP,read,save,receipt,sha,files,READER,SRC,now
from .ingest import OUT,ARMS,verify,HERE,DIARIES
from .compare import READ
from .rebuild import OLD_DENSE,DENSE

PUBLIC=ROOT/"output/diary-replay"
NAMES={"diary_v1":"V1 从日记建库","typed_v1":"V1 接收结构化记录","lightmem":"LightMem 原分段",
       "lightmem_covered":"LightMem 补齐分段","diary_v1_native":"日记版原生规划","typed_v1_native":"结构化版原生规划"}


def project_data():
    score=read(OUT/"scores.json")
    counts=read(OUT/"account.json")
    assert score["details"]==sha(OUT/"scored.json")
    rows=[]
    for method in NAMES:
        v=counts["shared"][method]
        rows.append(dict(method=method,label=NAMES[method],metric="choice" if method in ARMS else "native_plan",
                    n=600,correct=v["hits"],accuracy_percent=round(v["hits"]/6,4),
                    writer_input=v["writer"]["input_tokens"],writer_output=v["writer"]["output_tokens"],
                    build=v["writer"]["total_tokens"],intent=v["intent"]["total_tokens"],
                    reader_input=v["selection"]["input_tokens"],reader_output=v["selection"]["output_tokens"],
                    total_input=v["overall"]["input_tokens"],total_output=v["overall"]["output_tokens"],
                    total_tokens=v["overall"]["total_tokens"],tokens_per_query=round(v["overall"]["total_tokens"]/600,3),
                    calls=v["overall"]["calls"],caps=v["overall"]["caps"]))
    return score,counts,rows


def csv_data(name,rows):
    result=io.StringIO(newline="")
    w=csv.DictWriter(result,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    name.write_bytes(result.getvalue().encode("utf-8-sig"))


def compare_lines(arm,other):
    a,b=arm["total_tokens"],other["total_tokens"]
    return f"{a-b:+,} 个（{100*(a/b-1):+.2f}%）"


def generate():
    verify()
    PUBLIC.mkdir(exist_ok=True,parents=True)
    summary,ledger,rows=project_data()
    csv_data(PUBLIC/"costs.csv",rows)
    by_id={r["method"]:r for r in rows}
    d,t,l,c=rows[:4]
    previous=read(RUN/"costs.json")["logical_600"]
    baseline=previous["v1_evidence"]["total"]
    idx=read(OUT/"scored.json")
    choices=read(RUN/"matched/options.json")
    by_item=[]
    for row in idx:
        table=choices[row["id"]]
        back=lambda name:next((letter for letter,v in table.items() if v==row["results"][name]["choice"]),"INVALID")
        by_item.append(dict(id=row["id"],group=row["cluster"],language=row["language"],
              kind=row["kind"],gold=row["gold"],**{method:back(method) for method in ARMS},
              original_plan_ok=row["plans"]["typed_v1"]["correct"],diary_plan_ok=row["plans"]["diary_v1"]["correct"]))
    csv_data(PUBLIC/"picks.csv",by_item)
    table=[]
    for v in rows[:4]:
        table.append(f"|{v['label']}|{v['correct']}/600|{v['correct']/6:.2f}%|{v['build']:,}|{v['intent']:,}|"
              f"{v['reader_input']+v['reader_output']:,}|{v['total_input']:,}|{v['total_output']:,}|{v['total_tokens']:,}|")
    categories={"weak":"弱线索接续","switch":"同页换标签","drift":"习惯切换","scope":"偏好与期限",
                "path":"三份材料联用","uncertain":"需要追问"}
    part=[]
    for name,title in categories.items():
        z=summary["groups"][name]
        assert z["n"]==100
        part.append("|"+title+"|"+"|".join(str(z["choices"][m]) for m in ARMS)+"|")
    extraction=[]
    for k in sorted(ledger["extraction"]):
        x=ledger["extraction"][k]
        extraction.append(f"|{k}|{x['expected']:,}|{x['produced']:,}|{x['matched']:,}|")
    raw=ledger["raw"]
    days=read(OUT/"parsed-summary.json")
    bank=read(OUT/"bank-summary.json")
    unobserved=read(OUT/"no-evidence.json")
    orig=read(OUT/"recount-original/summary.json")
    current=read(OUT/"recount-fresh/summary.json")
    assert orig["mismatched"]==current["mismatched"]==0
    main=summary["diff_vs"]["lightmem"]
    vector=ledger["dense"]["diary-vectors"]
    native=summary["plans"]
    phys=ledger["inference"]
    lmem=read(RUN/"lightmem/audit.json")
    blockers=sum(o["verification"]["split_oom"] for o in raw.values())
    audit=read(OUT/"audit.json")
    outcome=audit["outputs"]
    reg=audit["events"]["register"]
    link=audit["events"]["link"]
    choice=audit["events"]["choice"]
    answerable=outcome["answerable"]
    asks=outcome["must_ask"]
    typed_read=summary["arms"]["typed_v1"]
    same_ids=audit["unchanged_front"]
    analysis=f"""**先看建库是否成功。** 这次新增的 V1 日记转换器要求模型输出 JSON 数组，任务配置必须是对象。在 {audit['no_registration']}/100 段历史中，没有任务通过登记。原始 {reg['source']} 条登记记录中，入库后仍保留全部原始字段的有 {reg['match_after_schema']} 条。按协议没有补齐、重试或剔除这些记录。

- 能确定任务的 500 道题上，日记 V1 选对 {answerable['diary_v1']['hits']} 道，LightMem 原分段选对 {answerable['lightmem']['hits']} 道，结构化 V1 选对 {answerable['typed_v1']['hits']} 道。另有 100 个请求应该主动追问，三组分别对 {asks['diary_v1']['hits']}、{asks['lightmem']['hits']}、{asks['typed_v1']['hits']} 道。始终追问也能答对 100 道，不能只看总分。
- {choice['source']:,} 次原始采纳中，解析后能按同日、页面、标签、任务和采纳属性严格匹配 {choice['match_before_schema']:,} 次，经过状态检查只保留 {choice['match_after_schema']:,} 次匹配。{link['source']:,} 条原始联用关系都能在抽取结果里找到，但只有 {link['match_after_schema']:,} 条通过了入库检查。无效的任务或材料会阻断后续记录。
- 日记 V1 有 {outcome['all']['diary_v1']['empty']} 次读取收到空证据。**低用量伴随着信息丢失，无法用来证明同等回答质量下的效率优势。** 这次测到的是新转换器与既有检索器组合的效果。它不能独立说明关联算法强弱，也没有改变原有的结构化系统。"""
    result=f"""# 从相同项目日记开始，V1 和 LightMem 各用多少 token？

**{ledger['done'][:10]} 复跑结果**　[开销明细](costs.csv) · [逐题选项](picks.csv) · [上一次实验](../v1/report.md)

## 先看同一份输入

V1 和 LightMem 都从 100 段日记的 1,490 个活动日开始。共同读取器各回答 600 条请求，V1 选对 {d['correct']} 条，LightMem 原分段选对 {l['correct']} 条。差值为 {main['mean']:+.2f} 个百分点，按 50 个项目做 10,000 次配对重采样的 95% 区间为 [{main['bounds95'][0]:+.2f}, {main['bounds95'][1]:+.2f}]。使用已见题单复跑，区间仅描述这批项目。

|系统|选对|正确率|4B 建库|意图|4B 读取|输入合计|输出合计|总 token|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

建库包括提取、处理偏好或更新记忆。每行都计入相同的意图识别和逐题选择。除正确数与正确率外，表内各数值列的单位均为 token。与 LightMem 原分段相比，日记版 V1 建库少用 {l['build']-d['build']:,} 个，全流程少用 {l['total_tokens']-d['total_tokens']:,} 个（{ledger['relative']['diary_v1']['saving_vs_original_lm']:.2%}）。只有结构化对照组能直接得到宿主提供的任务、参数、事件和关联。

{analysis}

## 上次的低用量能复现吗？

- 上次结构化 V1 证据组消耗 {baseline['total_tokens']:,} 个 token，本次为 {t['total_tokens']:,}。848 份前端请求和向量输入逐字节一致，前端有 {same_ids} 份输出 ID 序列与先前一致。600 份选项读取中，{typed_read['same_prompt']} 份提示和 {typed_read['same_ids']} 份输出 ID 序列与上次完全一致。
- 贪心生成仍有少量答案差异。结构化 V1、原分段和补齐版上次分别选对 290、87、97 题，本次分别为 {t['correct']}、{l['correct']}、{c['correct']} 题。三组与旧输出的 token 序列分别有 {600-typed_read['same_ids']}、{600-summary['arms']['lightmem']['same_ids']}、{600-summary['arms']['lightmem_covered']['same_ids']} 题不同。两次合批组合有变化，差异原因没有单独验证。所有首轮回复都保留。
- 结构化写入只需处理 248 条默认偏好。日记版增加 {raw['writer']['calls']:,} 次逐日抽取，输入 {raw['writer']['input_tokens']:,}、输出 {raw['writer']['output_tokens']:,}。另对抽出的 {raw['edits']['calls']} 条偏好原话运行原有解释器。两版的全流程用量相差 {compare_lines(d,t)}。
- 只看 V1 自己生成的完整计划，结构化组为 {native['typed_v1']['correct']}/600，日记组为 {native['diary_v1']['correct']}/600。日记组这 100 题全是正确追问，500 道有确定目标的题没有一份完整计划答对。原生计划不再调用 4B 选项读取器，分别消耗 {by_id['typed_v1_native']['total_tokens']:,} 和 {by_id['diary_v1_native']['total_tokens']:,} 个 token。原生完整计划与上表的记忆选择分开判定。
- 重新渲染聊天模板，独立核算旧记录 {orig['total']:,} 份和新记录 {current['total']:,} 份。输入长度、输出 ID 数量和解码文本均与回执一致。计入系统消息与聊天模板，排除左侧填充，保留模型实际返回的结束标记。核算记录包含复用项，不能相加作为账单。

## 同条件的范围

- 日记版写入仅接收时间戳和当天的完整原文。原始事件 ID、问题、答案、作用域真值都没有进入写入模型。估计的事件以时间顺序写入独立项目，格式不完整的行与无效事件保留在异常清单。没有用原始结构化数据回填。两种方法读到的同一份日记由模拟事件序列化而来，格式规整，结果不能代表开放式聊天。
- 模型均使用远端 Qwen3.5-4B BF16、贪心解码、关闭思考。建库抽取上限 16,000，窗口 32,768。意图、偏好和下游读取上限 2,048，窗口 16,384。数据、选项顺序、当前请求和提示模板固定。所有方法最多 12 条完整证据、1,536 个证据 token。严格比较单个任务、整套材料或明确追问。未截断输入，未按对错重试。
- 重新执行两种 V1 写入流程、两次向量编码和四组各 600 次选项读取。LightMem 沿用已核验的两版建库和检索记录，并完整计入对应写入成本。两版 LightMem 的 600 份读取提示各自与历史输入完全一致。各系统的记忆表示、抽取提示和索引机制保持各自设计，未强制填满 token 预算。
- 每题选项包含相同的当前任务清单。动作、参数、工具和运行编号只在独立的原生计划对照中计分。原生组在当前提问时接收客户端的任务、页面与标签字段。主表的共同读取器只收到证据、候选和当前请求，不看到规划结果。

## 六类请求的记忆选择

|每类 100 道|日记 V1|结构化 V1|LightMem 原分段|LightMem 补齐|
|---|---:|---:|---:|---:|
{chr(10).join(part)}

## 写入、运行时间与异常

日记版 V1 写入 4B 逐日抽取耗时 {raw['writer']['wall_seconds']/60:.1f} 分钟，偏好解释 {raw['edits']['wall_seconds']/60:.1f} 分钟。单独加载向量模型并编码 {vector['n']:,} 个不同字符串花费 {vector['seconds']:.1f} 秒，编码输入 {vector['input_tokens']:,} token。原分段 LightMem 旧运行从加载到检索结束共 {lmem['elapsed']/60:.1f} 分钟。各时间覆盖环节不同，不能直接据此给出端到端加速倍数。四组统一读取合批耗时 {raw['read']['wall_seconds']/60:.1f} 分钟。

本次实际新增 {phys['calls']:,} 次生成，输入 {phys['input_tokens']:,}、输出 {phys['output_tokens']:,}，共 {phys['total_tokens']:,} 个 4B token。各行重合的意图识别只实际运行一次。旧 LightMem 回执不重复计入新增量。未调用付费 API。硬件租金未知。生成用量不含嵌入和压缩成本。

- 逐日提取有 {days['empty_days']} 天未解析出事件，{days['dropped_lines_or_days']:,} 条行级或整日异常。另有 {bank['rejected']:,} 条事件未通过状态校验，包括 {audit['schema_errors']['bad configuration']} 条配置类型不符的登记记录。最终 {bank['report']['days_with_events']} 个活动日有入库事件。{len(unobserved)} 个查询因缺失任务或没有可用事件而提交空证据。
- 逐日抽取中 {phys['caps']} 份回复达到 16,000 个输出 token 上限，所在批次耗时 {audit['writer']['seconds_with_cap']/60:.1f} 分钟。因显存不足拆批 {blockers} 次。四组选项共 {sum(v['invalid'] for v in summary['arms'].values())} 份格式无效，全部计错。保留了所有首轮输出。
- 以下为离线诊断，在读取结束后与原始事件按项目、日期、类型和内容逐项核对，同一天重复使用的次数也计入。原始字段仅参与核查和结构化对照。

|事件|原始数量|入库数量|字段完全相同|
|---|---:|---:|---:|
{chr(10).join(extraction)}

[实验锁](../../runs/agent-memory-replay-20261216/policy.json) · [逐条结果](../../runs/agent-memory-replay-20261216/scored.json) · [用量回执](../../runs/agent-memory-replay-20261216/account.json) · [输入输出复算](../../runs/agent-memory-replay-20261216/recount-fresh/summary.json)
"""
    (PUBLIC/"report.md").write_text(result,encoding="utf8",newline="\n")
    return rows


if __name__=="__main__":
    assert __debug__
    generate()
