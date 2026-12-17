"""Make a solver-only input set and a separate offline answer key, both reproducible."""
from copy import deepcopy
import json
from pathlib import Path
from random import Random
from time import perf_counter
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .common import ROOT, SRC, RUN, sha, read, save, files, now, receipt, encode
from .measures import records
from .score_plans import evaluate, data
from .freeze import verify

OUT = ROOT / "output/v1/benchmark"
LOG = RUN / "benchmark"
NOTES = """# AgentOS 任务接续基准 V1

## 用法

只把 observations.jsonl 提供给参评系统。它有 100 段独立的模拟历史，每段 6 个独立请求。每段分开建库，不能合并同名项目。查询不能产生新记忆。输入为 UTF-8 JSON 行，每行一个工作区。

- 仅允许使用 events 中时间早于当前查询的事件。时间是 Unix 毫秒，按 UTC 日期计算试用窗口，首日包括在内。当前页面、标签和明确点名的任务由宿主提供。不得跨工作区共享提示或答案。
- register 登记任务、工具、默认参数和所需材料的有序角色。choice 是已采纳的行为，once 是一次性例外。scope 提供用户原话与明确的页面、目标任务。解释长期偏好、撤回、临时偏好与到期由参评系统完成。
- link 表示有方向的联用记录。resource 提供角色与材料值。set_default 和 repair 修改持续参数。run 是运行回执，failed 尚未修复时先检查，running 不重复启动，repair 修复指定失败。查询失败原因时，已修复的上次失败仍可定位。
- 查询没有唯一答案或约定不明时应追问。查询中的本次参数覆盖长期默认值，不得写回。系统不执行操作。
- 查询与返回记录以查询 id 对齐。每行输出一个带 id 和 plan 字段的 JSON 对象。如生成截断、拒答、格式错误或阻断性的无效写入，保留原答并另标 invalid=true，plan 可以设为 null，按错计。不能重试或只保留答对的输出。

## 输出协议

下面的 ID 和值为虚构的格式示例。propose 必须含实际工具和所有最终参数，三项材料如适用应写入 arguments。

    {"id":"q1","plan":{"action":"propose","task":"tx","tool":"bench","arguments":{"model":"4B","workers":2,"suite":"demo"}}}
    {"id":"q2","plan":{"action":"inspect","task":"tx","run_id":"job17"}}
    {"id":"q3","plan":{"action":"check","task":"tx","run_id":"job18"}}
    {"id":"q4","plan":{"action":"status","task":"tx","run_id":"job18","status":"running"}}
    {"id":"q5","plan":{"action":"clarify"}}

## 本地评测

答案文件另行提供。先保存完整预测，停止参评系统，再在独立环境运行以下命令。

    python score_plans.py answers.jsonl predictions.jsonl --save metrics.json

去掉仅供展示的顶层 options、error 和 output，逐字段严格比较 JSON 的值和类型。缺失按错计，拒绝重复或未知 ID。正确计 0 损失，多余追问计 1，其他错误计 5。分别报告正确、错误、多余追问、总覆盖、每题平均损失和配对双侧正确数。

50 个项目各有两种历史。同一个项目里的问题共享线索，不能按 600 个独立样本做显著性推断。测试对系统的行为要求明确，语言和任务为程序生成的受控模拟。它不衡量通用对话或真实用户准确率。发布后调参产生的结果应标为回归检查。
"""


def lines(path,rows):
    value = "".join(encode(r)+"\n" for r in rows).encode()
    if not path.exists():
        path.write_bytes(value)
    assert path.read_bytes()==value


def build():
    t=perf_counter()
    verify()
    OUT.mkdir(exist_ok=True,parents=True)
    LOG.mkdir(exist_ok=True,parents=True)
    cases,answers=records("independent")
    public=[]
    private=[]
    for case,ref in zip(cases,answers,strict=True):
        row=deepcopy(case)
        for event in row["events"]:
            if event["kind"]=="scope":
                for k in ("op","scope","days"):
                    event.pop(k,None)
        for question in row["queries"]:
            assert set(question)=={"id","time","project","view","context","text","task"}
            assert max(e["time"] for e in row["events"])<question["time"]
        public.append(row)
        private.extend(dict(id=question["id"],kind=question["kind"],cluster=ref["cluster"],
                       distribution=ref["distribution"],world=ref["world"],days=question["days"],
                       language=case["lang"],plan=question["plan"]) for question in ref["questions"])
    Random(4912).shuffle(public)
    assert {q["id"] for c in public for q in c["queries"]}=={y["id"] for y in private}
    assert len(private)==600
    observed=OUT/"observations.jsonl"
    key=OUT/"answers.jsonl"
    scorer=OUT/"score_plans.py"
    manual=OUT/"README.md"
    lines(observed,public)
    lines(key,private)
    scorer.write_bytes((SRC/scorer.name).read_bytes())
    manual.write_bytes(NOTES.encode())
    candidate=OUT/"inputs-and-scorer.zip"
    with ZipFile(candidate,"w") as z:
        for f in (observed,manual,scorer):
            z.writestr(ZipInfo(f.name,date_time=(2026,12,15,0,0,0)),f.read_bytes(),compress_type=ZIP_DEFLATED)
    with ZipFile(candidate) as z:
        assert z.testzip() is None and key.name not in z.namelist()
    root=RUN/"independent/native"
    raw=read(root/"details.json")
    summary=read(root/"summary.json")
    assert sha(root/"details.json")==summary["outputs"]
    info={}
    for name in summary["methods"]:
        path=LOG/(name+".jsonl")
        predictions=[dict(id=r["id"],plan=(r["main"] if name=="v1" else r["alternatives"][name])["plan"],
                          invalid=bool(r["scores"][name]["invalid"])) for r in raw]
        lines(path,predictions)
        stats,rows=evaluate(list(data(key)),data(path))
        lookup={z["id"]:z for z in rows}
        for r in raw:
            assert all(r["scores"][name][k]==lookup[r["id"]][k] for k in ("correct","wrong","extra","invalid"))
        assert stats["both"]==summary["panels"]["all"]["methods"][name]["both"]
        info[name]=stats["sections"]["overall"]
    receipt(LOG/"summary.json",dict(done=now(),seconds=perf_counter()-t,
       source=files([Path(__file__),SRC/"score_plans.py",root/"details.json"]),
       output=files([observed,key,scorer,manual,candidate]),counts=info,
       input_tokens=0,output_tokens=0,api_cny=0,note="Scoring-only parity on every stored structured arm."))
    print(len(info),"methods checked",info["v1"])


if __name__=="__main__":
    assert __debug__
    build()
