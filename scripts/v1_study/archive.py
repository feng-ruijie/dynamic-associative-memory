"""Create newline-stable summaries with relative raw paths, then register them in the project index."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from .common import ROOT, RUN, SRC, CORE, EXP, READER, OLD, sha, files, now, read
from . import freeze, account

OUT = ROOT/"output/v1"
INDEX = EXP.parent/"current-results.json"
STEM = "agent-v1-"
DATE = "-20261215.json"
TITLE = {"intent":"V1 / 旧对照续收与意图识别","public":"V1 / 公开仓库独立验证",
         "native":"V1 / 600 条受控接续与消融","external":"V1 / LightMem 同题同读取器",
         "delivery":"V1 / 交付、用量和检查"}


def group(root):
    if root.is_file():
        return [root]
    assert root.is_dir(),root
    return [p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts]


def phase(name, scope, summary, paths):
    archive = EXP/(STEM+name+DATE)
    payload = dict(name=TITLE[name],status="complete",done=now(),raw=RUN.relative_to(ROOT).as_posix(),
                   scope=scope,**summary,
                   artifacts=files([p for root in paths for p in group(root)]))
    if archive.exists():
        previous = read(archive)
        payload["done"]=previous["done"]
        assert previous==json.loads(json.dumps(payload)),archive
    else:
        with archive.open("x",encoding="utf8",newline="\n") as f:
            json.dump(payload,f,indent=2,ensure_ascii=False,allow_nan=False)
            f.write("\n")
    print(name,len(payload["artifacts"]),sha(archive))
    return dict(name=TITLE[name],scope=scope,path=archive.relative_to(ROOT).as_posix(),
                sha256=sha(archive),hash_field="artifacts")


def intent():
    cont = RUN/"continuation"
    earlier = read(cont/"verified.json")
    assert sha(cont/"raw.jsonl")==earlier["complete"]
    assert (cont/"raw.jsonl").read_bytes().startswith((OLD/"raw.jsonl").read_bytes())
    assert sha(OLD/"raw.jsonl")==earlier["prefix"]
    desc = read(cont/"report.json")
    folders = ("intent-dev","intent-regression","intent-transfer")
    dev,reg,test = [read(RUN/name/"report.json") for name in folders]
    sources = [READER,OLD/"raw.jsonl",SRC/"continuation.py",SRC/"resume_score.py",*SRC.glob("intent*.py"),
               SRC/"common.py",CORE/"intent.py",CORE/"request.py"]
    return phase("intent","此前缺少的 1,152 次附加读取消耗已补齐，原有 768 个主计划完全一致。"
            "四分类 JSON 在已见请求上将意图正确数从 256 提至 768，严格计划从 364 提至 706。"
            "另测 240 种表述，识别正确 232 条，2 条误判为重跑。",
        dict(model="Qwen3.5-4B",precision="BF16",api_cny=0,continuation=dict(
                earlier=2688,added=earlier["added"],full_receipt=desc["cost"],
                results=desc["results"]["all"],record_unchanged=earlier["unchanged_primary"],
                cost_note="Only new receipts charged to this goal. One new cap. Eight caps across both windows.",
                incident=read(cont/"timing-fix.json")["note"]),
          development=dev["counts"],regression=reg["arms"],transfer=test["results"],
          test_measure="Exact requested intent. 80 base prompts with three prefixes each, not 240 independent users.",
          regression_note=reg["limitation"],additional_writes=0,
          generation={k:account.reader(k) for k in folders}),
        [cont,*(RUN/name for name in folders),*sources])


def public():
    folder=RUN/"public"
    config=read(folder/"registered.json")
    original=read(folder/"attempt-0.json")
    final=read(folder/"attempt-1.json")
    assert len(final["results"])==24 and all(r["n"]>0 for r in final["results"])
    assert all(sha(ROOT/k)==v for k,v in config["inputs"].items())
    results=read(folder/"results.json")
    deployed=read(folder/"deployed.json")
    assert results["local_remote_exact"] and deployed["exact_choices"]
    highlights={}
    for k,d in results["results"].items():
        assert sha(folder/(k+".out.npz"))==read(folder/(k+".done.json"))["out"]
        highlights[k]={x:d[x] for x in ("n","eligible","only_unseen","singletons","reachable","selective","projects")}
        highlights[k]["hit3"]={s:v["metrics"]["hit3"] for s,v in d["panels"].items()}
        highlights[k]["timing"]=dict(design=read(folder/(k+".design.json"))["seconds"],
                                     inference=read(folder/(k+".done.json"))["seconds"])
    return phase("public","独立 24 个仓库、33,178 次一父链提交。已见文件加入共改次数后，项目平均 Hit@3 从 63.09% 到 66.69%。"
              "新文件加入相似文件的共改历史后从 46.17% 到 55.08%。只衡量文件联想。",
        dict(registered=config["registered"],primary=config["primary"],metric=config["metric"],
             history=config["history"],sources=final["results"],projects=24,previous=config["earlier_repositories"],
             commits=sum(r["n"] for r in final["results"]),ranking=highlights,verification=deployed,
             data_seconds=original["seconds"]+final["seconds"],failed_first=[r["repo"] for r in original["results"] if not r.get("n")],
             anomaly="Reused completed repository histories. Recovered rails/rails transport on a subsequent fetch.",
             hardware="Remote and local numerical inference, prior frozen weights, no language model.",
             input_tokens=0,output_tokens=0,api_cny=0,caveat=results["limits"]),
        [folder,*SRC.glob("public*.py"),*(ROOT/k for k in config["inputs"]),OUT/"figures/public.png"])


def native():
    protocol=freeze.verify()
    p=RUN/"independent"
    root=p/"native"
    main=read(root/"summary.json")
    assert sha(root/"details.json")==main["outputs"]
    pilot=read(RUN/"calibration/initial-report.json")
    calibration=read(RUN/"calibration/native/summary.json")
    follow=read(root/"contrast.json")
    runs=("calibration-front","independent-front")
    models={name:account.reader(name) for name in runs}
    traces=read(RUN/"behavior/report.json")
    return phase("native","50 个独立模拟项目、100 段历史、600 个请求。V1 完整计划 561/600，局部衰减 559/600。"
            "差值 +0.33 个百分点，97.5% 区间跨零。误判 23 对 40，多余追问 16 对 1。"
            "250 对应答不同的请求中，两边都正确为 224 对和 230 对。",
        dict(protocol=sha(RUN/"protocol.json"),registered=protocol["registered"],primary=protocol["primary"],
             data=read(p/"dataset.json"),design=protocol["design"],scoring=protocol["score"],
             model="Qwen3.5-4B",precision="BF16",api_cny=0,generation=models,
             vectors={name:read(RUN/name/"vector.done.json") for name in ("development","calibration","independent")},
             timing=main["timing"],frontend=main["front_end"],metrics=main["panels"]["all"],effect=main["effect"],
             breakdown={k:{a:v["methods"][a] for a in ("v1","decay","matched_decay","semantic","count")}
                 for k,v in main["panels"].items() if k!="all"},posthoc=follow,behavior=traces,
             calibration=dict(initial=pilot["results"]["all"],final=calibration["panels"]["all"],
                 note="Updated the unresolved-preference scope and sustained-change rule only in development. "
                      "The separate 600 queries were generated after freezing the implementation."),
             caution="Synthetic data. Query variants and project histories are not independent. "
                     "Gap panels do not use repeated measurements of identical profiles."),
        [RUN/"protocol.json",*(ROOT/k for k in protocol["inputs"]),CORE,*(RUN/name for name in runs),
         RUN/"development",RUN/"calibration",p,RUN/"behavior",SRC/"initial.py",SRC/"behavior.py",
         SRC/"contrast.py",OUT/"figures/plans.png",OUT/"figures/adaptation.png"])


def external():
    freeze.verify()
    report=read(RUN/"matched/report.json")
    methods=report["panels"]["all"]["methods"]
    gain=report["effects"]["v1_evidence-lightmem"]["exact_memory"]
    n=lambda key:methods[key]["exact_memory"]
    names=("lm-dev","lm-cover-dev","lightmem","lightmem-covered")
    arms={}
    for name in names:
        s=read(RUN/name/"audit.json")
        arms[name]=dict(measurement=account.writer(name),logical=s["logical"],evidence=s["statistics"],
                      revision=s["protocol"]["rev"],config=s["protocol"]["config"],environment=s["environment"])
    return phase("external",f"共同 4B 读取器，600 条记忆选择。V1 证据 {n('v1_evidence')} 条正确，"
        f"LightMem 原分段 {n('lightmem')} 条，保留末轮全部分段 {n('lightmem_covered')} 条。"
        f"相对原分段差值 {gain['mean']:+.2f} 个百分点。Agent 日记适配，非 LoCoMo 成绩。",
        dict(protocol=sha(RUN/"protocol.json"),model="Qwen3.5-4B",precision="BF16",api_cny=0,
             dataset=read(RUN/"independent/dataset.json"),write=arms,reader=account.reader("matched"),
             arms=report["arms"],panels=report["panels"],effects=report["effects"],
             checks=read(RUN/"matched/contrast.json"),logical_costs=read(RUN/"costs.json")["logical_600"],
             comparison_table=read(RUN/"matched/comparison.json")["summary"],
             confirmed_inputs=read(RUN/"matched/exposure-summary.json"),
             reader_diagnostics=read(RUN/"matched/diagnostics.json"),
             paired_choices=read(RUN/"matched/comparison.json")["paired"],
             scoring=read(RUN/"protocol.json")["score"],scope_note=read(RUN/"protocol.json")["fairness"],
             budget=read(RUN/"protocol.json")["evidence"],comparison=read(RUN/"protocol.json")["baseline"],
             stopping=read(RUN/"snapshots/tails.json")["total"]),
        [RUN/"protocol.json",RUN/"matched",*(RUN/k for k in names),RUN/"costs.json",RUN/"snapshots",
         RUN/"checkpoints",RUN/"post-shutdown.json",SRC/"checkpoints.py",SRC/"tails.py",SRC/"external_plot.py",
         SRC/"comparison.py",SRC/"comparison.html",SRC/"evidence_audit.py",SRC/"diagnostics.py",OUT/"comparison.html",
         OUT/"comparison.csv",OUT/"picks.csv",OUT/"figures/v1-vs-lightmem.png",
         *[SRC/(k+".py") for k in ("light","light_complete","batch","diary","lm_probe","lm_audit","recall",
                "external","contrast","account","sensitivity","measures")],
         ROOT/"runs/locomo-4b-official-20261212/sources/light_transport.py",READER,OUT/"figures/lightmem.png"])


def delivery():
    costs=read(RUN/"costs.json")
    release=RUN/"interface"
    checks=read(release/"release/checks.json")
    tests=read(release/"tests.json")
    budget=costs["all_llm"]
    return phase("delivery",f"可安装的本地 V1，152 种预计算示例状态。{tests['passed']} 项测试通过。"
                 f"本轮新增 4B 生成 {budget['calls']:,} 次，输入和输出共 {budget['total_tokens']:,} token。"
                 "向量编码另计。未调用收费 API。",
        dict(costs=costs,release=read(release/"wheel.json"),browser=read(release/"browser.json"),
          comparison_browser=read(release/"comparison-browser.json"),
          tests=tests,facade_regression=checks["panels"]["all"],same_as_frozen=checks["identical"],
          additional_checks=checks["instructions"],before=read(release/"preview/checks.json")["panels"]["all"],
          caveat="Post-study deployment checks. Original pre-release over-refusal trace retained. "
                 "Offline demo has no local LLM, typed preference effects supplied by host. No execution."),
        [release,RUN/"benchmark",RUN/"costs.json",OUT,ROOT/"agentos_memory",CORE,SRC,
         ROOT/"tests/test_v1_api.py",ROOT/"tests/test_v1_benchmark.py"])


def register(new):
    idx=read(INDEX)
    paths={r["path"] for r in new}
    idx["records"]=[*new,*(r for r in idx["records"] if r["path"] not in paths)]
    idx["as_of"]=now()[:10]
    temp=INDEX.with_suffix(".v1.tmp")
    with temp.open("x",encoding="utf8",newline="\n") as out:
        json.dump(idx,out,indent=2,ensure_ascii=False,allow_nan=False)
        out.write("\n")
    assert read(temp)==idx
    temp.replace(INDEX)


if __name__=="__main__":
    assert __debug__
    groups = [native(),public(),intent()]
    if "--completed" in sys.argv:
        groups = [delivery(),external(),*groups]
    register(groups)
