"""Render the final report only after both ingestion protocols and the shared reader pass checks."""
from pathlib import Path
from time import perf_counter
import re
from .common import ROOT,RUN,SRC,now,read,sha,receipt,files
from .freeze import verify

OUT=ROOT/"output/v1"
BASE=RUN/"independent/native"
LABELS={
    "latest":"最近一次已采纳任务", "semantic":"向量相似度", "frequency":"全局频率", "binary":"是否出现过",
    "count":"局部累计次数", "decay":"局部衰减", "reinforced":"仅关联后验", "adaptive":"自适应混合对照",
    "matched_decay":"衰减加同等追问门槛", "v1":"**动态关联 V1**", "no_shift":"移除持续转向",
    "no_context":"移除标签","no_scope":"移除偏好范围","no_link":"移除材料联用","permuted":"打乱配对"}
READERS={"v1_evidence":"V1 证据","lightmem":"LightMem 原分段","lightmem_covered":"LightMem 保留全部末轮分段",
         "semantic_evidence":"向量选原始证据","recent_evidence":"最近原始证据","lightmem_60":"LightMem 原分段 · 60",
         "covered_60":"LightMem 保留全部末轮分段 · 60","full_journal":"完整日记"}


def native_table():
    report=read(BASE/"summary.json")["panels"]["all"]["methods"]
    pairs=read(BASE/"contrast.json")["by_pair"]
    rows=[]
    for arm,title in LABELS.items():
        score=report[arm]
        rows.append(f"|{title}|{score['correct']}|{score['wrong']}|{score['extra']}|{pairs['different_target/'+arm]['both']}|")
    return "\n".join(rows)


def diagnostic_notes():
    extra=read(RUN/"matched/diagnostics.json")
    m,l,s="v1_evidence","lightmem","semantic_evidence"
    all_rows=extra["panels"]["all"]["hits"]
    paths=extra["panels"]["path"]["hits"]
    nonpath=extra["panels"]["apart_from_path"]
    signal=nonpath["paired_v1_vs"][s]
    lo,hi=signal["bounds95"]
    counts=extra["choices"]
    return f"""### 差距主要来自哪里

**对比 LightMem 时，同页换标签和找齐材料的差距最大。** 同页换标签的 100 题，V1 证据答对 75 条，原分段 8 条，补齐版 9 条。每对历史的问题和备选任务相同，只看要求答案发生变化的 250 对请求，V1 有 85 对两边都选对，原分段有 3 对，补齐版有 9 对。即使只看原分段完全没有漏日的 372 题，V1 仍选对 182 题，LightMem 原分段选对 55 题。漏日无法解释全部差距。

**要判断联用记录的作用，还要看相同原始事件的向量对照。** 这一组与 V1 的证据平均长度接近。V1 比向量检索净多答对 {all_rows[m]-all_rows[s]} 题，其中 {paths[m]-paths[s]} 题来自找齐三项材料。把材料题单列后，其余 500 题 V1 答对 {nonpath['hits'][m]} 题，向量检索答对 {nonpath['hits'][s]} 题，差 {signal['mean']:+.2f} 个百分点，探索性 95% 配对区间 [{lo:+.2f}, {hi:+.2f}]。这支持有向联用路径在本题型上的价值，尚不能证明自适应权重在所有任务上都有收益。

**遇到不确定性时，直接交给 4B 选择会漏掉追问。** V1 证据组在全部 600 题中只选过 {counts[m]['choices']['Q']} 次 Q，而且选在了有明确答案的请求上。在 100 个需要追问的请求中，V1 证据组正确追问 0 次，LightMem 原分段正确追问 {counts[l]['clarification']['appropriate']} 次，补齐版正确追问 17 次。LightMem 原分段还有 {counts[l]['clarification']['unneeded']} 次在可解题中选择追问。V1 原生规划使用证据门槛和状态检查，正确追问 {extra['native_correct_asks']} 次。系统应用中需要保留这一层。

**绝对分数也要关注。** 计入 Q 后，500 题有 6 个选项，100 题有 9 个选项。逐题均匀随机选取的期望正确率为 {extra['expected_uniform_rate']:.2%}。两种 LightMem 写入方式都接近这个数值。这只是本套选择题的算术参照，没有检验模型是否在随机作答。完整日记组只对 187 题，表明给 4B 全部原始记录也不足以稳定完成这类关系推断。上述拆分为事后诊断。[诊断记录](../../runs/agent-memory-v1-20261215/matched/diagnostics.json)"""


def external():
    report=read(RUN/"matched/report.json")
    d=report["panels"]["all"]["methods"]
    key=report["effects"]["v1_evidence-lightmem"]["exact_memory"]
    lo,hi=key["bounds975"]
    audits=[read(RUN/v/"audit.json") for v in ("lightmem","lightmem-covered")]
    reads=read(RUN/"matched/contrast.json")["by_pair"]
    def share(a):
        return f"{d[a]['exact_memory']}/600（{d[a]['exact_memory']/6:.2f}%）"
    headline=(f"**换成同一个 4B 读取器**，V1 证据选对 {share('v1_evidence')}，LightMem 原分段选对 {share('lightmem')}，"
              f"保留末轮全部分段后选对 {share('lightmem_covered')}。V1 对原分段差值 {key['mean']:+.2f} 个百分点，"
              f"项目配对 97.5% 区间为 [{lo:+.2f}, {hi:+.2f}]。比较对象是这套任务的证据供给与读取方式。")
    table=[]
    for k,label in READERS.items():
        r=d[k]
        a=report["arms"][k]
        table.append(f"|{label}|{r['exact_memory']}|{r['correct']}|{r['invalid']}|{a['explicit_asks']}|"
                     f"{reads['different_target/'+k]['both']}|{a['evidence']/600:.1f}|")
    write=[]
    for title,z in zip(["原分段","保留全部末轮分段"],audits):
        a=z["statistics"]
        w=z["logical"]
        write.append(f"|{title}|{a['entered']}/{a['days']}|{a['affected']}|{w['extract']} / {w['update']}|"
                     f"{a['empty_extractions']}|{a['pre']} → {a['post']}|{a['empty_reads']}|{w['caps']}|")
    sub=[]
    for arm,title in list(READERS.items()):
        panels=report["panels"]
        fields=["weak","switch","drift","scope","path","uncertain"]
        by_cat=[str(panels["kind/"+k]["methods"][arm]["exact_memory"]) for k in fields]
        by_lang=[str(panels["language/"+k]["methods"][arm]["exact_memory"]) for k in ["zh","en"]]
        sub.append("|"+title+"|"+"|".join(by_cat+by_lang)+"|")
    original,covered=audits
    paired=read(RUN/"matched/comparison.json")["paired"]
    evidence=read(RUN/"matched/exposure-summary.json")
    ledger=read(RUN/"costs.json")["logical_600"]
    subgroup=[]
    for k,label in [("all","全部请求"),("resolvable","有确定目标"),("intact","原分段没有缺日"),
                    ("missed_days","原分段缺少活动日")]:
        pair=paired[k]["lightmem"]
        exp=evidence["groups"].get(k)
        vs=pair["both"]+pair["v1_only"]
        ls=pair["both"]+pair["other_only"]
        revised=paired[k]["lightmem_covered"]
        cs=revised["both"]+revised["other_only"]
        if exp is not None:
            assert (vs,ls,cs)==tuple(exp[m]["exact"] for m in ("v1_evidence","lightmem","lightmem_covered"))
        subgroup.append(f"|{label}|{pair['n']}|{vs}|{ls}|{cs}|{pair['v1_only']}|{pair['other_only']}|")
    reduced=100*(1-ledger["v1_evidence"]["total"]["total_tokens"]/ledger["lightmem"]["total"]["total_tokens"])
    a,b,c=(evidence["groups"]["all"][k] for k in ("v1_evidence","lightmem","lightmem_covered"))
    covered_gain=report["effects"]["lightmem_covered-lightmem"]["exact_memory"]
    cl,ch=covered_gain["bounds95"]
    text=f"""将每个工作区序列化成按日排列的中英文项目日记。使用 [LightMem 上游固定提交](https://github.com/zjunlp/LightMem/tree/80211869f55e9c2276a7e7f564356d6cb03b7d8c) 的 LoCoMo 建库配置、LLMLingua-2 压缩、主题分段、扁平抽取提示、作者解析和转换、Qdrant、阈值 0.90 的离线更新、all-MiniLM-L6-v2 及组合检索。用户日记配空助手回复。生成调用改用本地 4B BF16 批处理，按完整消息哈希回放首轮输出。任务内容和评分为本项目适配，不能与论文 LoCoMo 问答分数横比。

### 同一个模型读取两边的证据

[交互式逐题对照](comparison.html) · [汇总表](comparison.csv) · [600 题的参考选项和八组首轮选择](picks.csv)

![V1 与两种 LightMem 写入方式的同预算对比](figures/v1-vs-lightmem.png)

每个请求得到固定、打乱后的候选顺序。任务题选择一个任务，材料题一次选齐三项，Q 表示追问。严格 JSON 只能有一个 pick 字段。没有选对整套材料就不得分。状态解析和意图复用同一套规则，不能靠状态层拒绝错误选项来冒充正确追问。

主对照最多 12 条完整证据和 1,536 个证据 token，按时间展示。装不下的条目跳过，记录实际用量。候选、当前请求与系统提示另计。V1 优先给当前页面的偏好原话、同场景的跨日采纳，以及路径上的联用证据，再用向量结果补齐。**不把 V1 的计划和分数交给读取器。** LightMem 给出检索的记忆内容。V1 有结构化活动记录的优势，LightMem 要先从日记提取记忆。这个比较包含写入、表示、检索和读取的共同影响。

|证据来源|选对 / 600|计划正确 / 600|无效输出|主动追问|两边都对 / 250|平均证据 token|
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

最后三行放宽证据预算。LightMem 最多取前 60 条，并保留组合检索返回顺序。完整日记直接提供全部 13 至 16 个活动日。三个对照依然只允许一次回答。

|证据来源|弱线索|换标签|习惯切换|偏好期限|材料|追问|中文 / 300|英文 / 300|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(sub)}

六个题型分别有 100 条。上表是记忆选择正确数，各题型和语言拆分只描述现象。

### 哪些题改变了结论

|观察范围|题数|V1 正确|原分段正确|补齐正确|仅 V1 对¹|仅原分段对¹|
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(subgroup)}

¹ 最后两列只比较 V1 与原分段。最后两行按原分段写入前的日期覆盖划分，包含 62 段完整历史和 38 段有遗漏的历史。每一段均有 6 题。

补齐分段相对原分段变化 {covered_gain['mean']:+.2f} 个百分点，探索性 95% 配对区间为 [{cl:+.2f}, {ch:+.2f}]。补齐后，抽取、更新和排序都有可能改变。放宽到前 60 条后，原分段和补齐版的正确数分别变为 {d['lightmem_60']['exact_memory']} 和 {d['covered_60']['exact_memory']}。这两组还保留了检索顺序，不能把分数变化完全归因于证据长度。

只检查实际送入模型的记录正文，排除问题和候选项。在可解的 500 题中，V1、原分段、补齐版分别有 {a['all_ids']}、{b['all_ids']}、{c['all_ids']} 题能逐字找到任务编号或同时找到全部三个材料编号。出现编号不能证明关系正确，没出现编号也可能凭标题判断。三组分别有 {a['missing_budget']}、{b['missing_budget']}、{c['missing_budget']} 道题因长度预算跳过至少一条候选证据，分母为全部 600 题。[逐题证据核验](../../runs/agent-memory-v1-20261215/matched/exposure-summary.json)

![共同读取器选择与每种方法的生成用量](figures/lightmem.png)

在同一读取器口径下，V1 证据组相对原分段的 4B 总用量减少 {reduced:.1f}%。此处包括写入、意图和选择。向量编码、压缩和主机成本另计。下方用量表列出具体输入与输出。

{diagnostic_notes()}

### 追踪 LightMem 的写入

开发试跑时发现，最后一个回合如果同时触发自动分段与强制刷新，强制分段的返回值会覆盖之前发出的列表。原分段在四段开发历史的 58 个活动日中有 40 天进入抽取请求。主对照保留上游行为，另一组统一合并两份列表。两个方案均在正式题集生成前确定。没有按题目答对与否改写、恢复或替换任何输出。

|写入流程|进入抽取的活动日|有缺日的历史 / 100|抽取 / 更新调用|空抽取|更新前 → 后条目|空检索|生成触顶|
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(write)}

“进入抽取”仅表示对应日期出现在抽取请求的来源映射中，不保证每件事最终被正确写入或找回。第二组对同一工作区、同阶段、完全相同的输入一对一复用 {covered['logical']['calls']-covered['physical']['calls']} 个回执。变化的请求全部重新生成。原版轻量向量模型、文本压缩及 4B 的结构化抽取能力都会影响结果，不能把差值全部归结为动态关联。

[原分段审计](../../runs/agent-memory-v1-20261215/lightmem/audit.json) · [补齐分段审计](../../runs/agent-memory-v1-20261215/lightmem-covered/audit.json) · [共同读取器](../../runs/agent-memory-v1-20261215/matched/report.json) · [逐题回答](../../runs/agent-memory-v1-20261215/matched/details.json)"""
    return headline,text


def costs():
    ledger=read(RUN/"costs.json")
    amount=ledger["all_llm"]
    rows=[]
    for k,name in {"native_agent":"V1 原生计划",**READERS}.items():
        entry=ledger["logical_600"][k]
        a=entry["total"]
        rows.append(f"|{name}|{entry['writer']['total_tokens']:,}|{entry['intent']['total_tokens']:,}|"
                     f"{entry.get('reader',{}).get('total_tokens',0):,}|{a['input_tokens']:,}|{a['output_tokens']:,}|"
                     f"{a['total_tokens']:,}|")
    a,b=(ledger["physical"][v] for v in ("lightmem","lightmem-covered"))
    p=ledger["physical"]["matched"]
    return f"""以下按每种方法单独服务 600 次请求所需的逻辑用量统计。所有方法都计入同一套意图识别。V1 的写入计入 248 份偏好解析，LightMem 计入原始抽取和更新。仅比较如何选择记忆时，可扣除每行相同的意图成本。V1 原生计划直接解析状态，不额外调用选项读取器。

|方法|4B 写入|4B 意图|4B 选项读取|输入合计|输出合计|总 token|
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

**这些行不能相加。** 实际运行中意图输出和相同写入回执可以复用。计入开发、续收、测试和全部对照后，本轮新增 4B 调用 {amount['calls']:,} 次，输入 {amount['input_tokens']:,}、输出 {amount['output_tokens']:,}，合计 {amount['total_tokens']:,} 个 token，触顶 {amount['caps']} 次。输出包含正常返回的结束标记，输入不含补齐位。没有支付 API 费用，硬件租用成本未知。

向量编码单独统计。正式题集中，Qwen3-Embedding-0.6B 对 2,473 个不同字符串编码，输入 25,844 token，耗时约 55.6 秒。只缓存重复文本的向量，不删除重复请求。开发与正式向量编码合计输入 {ledger['embedding_inputs']:,} token。LightMem 的压缩器和 MiniLM 编码器没有单独统计输入 token。表中 4B 消耗不等于全部计算开销。

- V1 将 100 段已解析历史写入 SQLite 合计 0.70 秒。意图和偏好合批共约 226.6 秒，未拆出单独的偏好生成墙钟时间。命中本地向量缓存、已解析意图后，600 次检索及计划的中位数为 1.63 ms，P95 为 2.49 ms。每次查询会重放当前项目的可见前缀，不能把小库延时外推到长期大库。
- LightMem 原分段从加载至完成检索用时 {a['wall_seconds']/60:.1f} 分钟，保留全部末轮分段的追加运行用时 {b['wall_seconds']/60:.1f} 分钟。两组实际生成分别耗时 {a['generate_seconds']/60:.1f} 和 {b['generate_seconds']/60:.1f} 分钟。共同读取器的 4,800 个请求用时 {p['wall_seconds']/60:.1f} 分钟。各进程存在重叠，补齐组共享部分回执。不可用 SQLite 写入时间除以对方全流程时间声称端到端加速倍数。
- 共同读取器共记录 403 批，3 个批次在返回前显存不足，按协议拆成小批次。最长输入 6,608、最长输出 14 个 token，4,800 份首轮回复均正常结束。6 份回复用任务编号代替选项字母，按无效计错，V1 证据组占 2 份。没有改写、补答或重抽。上述触顶均发生在较早的续收或建库阶段。
- 完整性检查覆盖 261 项测试、4 种浏览器宽度的 60 次交互检查、独立安装以及单独判分器对 25 种策略共 15,000 条预测的一致性。所有检查使用已经保存的回执或本地示例。

[实际开销及口径](../../runs/agent-memory-v1-20261215/costs.json) · [安装核验](../../runs/agent-memory-v1-20261215/interface/wheel.json) · [测试日志](../../runs/agent-memory-v1-20261215/interface/tests.log)"""


def render():
    start=perf_counter()
    verify()
    headline,comparison=external()
    text=(SRC/"report-template.md").read_text("utf8")
    stamp=read(RUN/"costs.json")["done"][:10]
    for field,value in dict(STAMP=stamp,NATIVE_TABLE=native_table(),MAIN_RESULT=headline,EXTERNAL=comparison,COST=costs()).items():
        assert text.count("{{"+field+"}}")==1
        text=text.replace("{{"+field+"}}",value)
    assert "{{" not in text
    for local in re.findall(r"\]\(([^)]+)\)",text):
        if not local.startswith("https://"):
            assert (OUT/local).is_file(),local
    report=OUT/"report.md"
    report.write_text(text,encoding="utf8",newline="\n")
    print(sha(report),len(text))


if __name__=="__main__":
    render()
