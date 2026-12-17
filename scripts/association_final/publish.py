"""Render a local results reader and a portable evidence packet, without mixing scoring protocols."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
import csv,html,base64,json,re,shutil
import markdown

from .trial import DIR,WORK,PUBLIC,EXP,ROOT,read,sha,now,files,validate
from . import overview,plots
from .ledger import OLD,EXTRA,SNAP,write_csv
from .dispositions import dispositions
from scripts.v1_study.common import receipt
INDEX=EXP.parent/"current-results.json"
RESULT=EXP/"association-final-20261217.json"


def table(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def build_html():
    plots.main()
    src=overview.render()
    (PUBLIC/"report.md").write_text(src,encoding="utf8",newline="\n")
    for name in ("dose.csv","switch.csv","pairs.csv","switch-trace.csv","threshold.csv"):
        shutil.copyfile(WORK/name,PUBLIC/name)
    for dest in re.findall(r"\]\(([^)]+)\)",src):
        assert (PUBLIC/dest).is_file(),dest
    chapter=markdown.markdown(src,extensions=["tables","sane_lists"])
    chapter=re.sub(r'<h2>(\d\d)　',r'<h2 id="s\1"><span>\1</span> ',chapter)
    chapter=chapter.replace("<table>",'<div class="horizontal"><table>').replace("</table>","</table></div>")
    for name in ("01-co-use","02-switch"):
        image=base64.b64encode((PUBLIC/(name+".png")).read_bytes()).decode()
        chapter=chapter.replace('src="'+name+'.png"','src="data:image/png;base64,'+image+'"')
    rows=table(PUBLIC/"catalog.csv")
    assert len(rows)==115 and len({r["code"] for r in rows})==115
    index=read(WORK/"final-quality.json")
    assert Counter(r["use"] for r in rows)==Counter(index["registry"])
    assert set(z["code"] for z in index["rows"])=={r["code"] for r in rows if r["use"] in ("保留","专题","限定")}
    summary=[]
    labels={"保留":"主线","限定":"对照","专题":"专题","诊断":"诊断","隔离":"不报分","存档":"存档"}
    for row in rows:
        name=html.escape(row["name"])
        path=html.escape(row["source"],quote=True)
        scope=html.escape(row["reason"])
        lab=labels[row["use"]]
        summary.append(f'<tr data-level="{lab}"><td>{row["code"]}</td><td>{lab}</td><td><a href="../../{path}">{name}</a></td><td>{scope}</td></tr>')
    options="".join(f'<option value="{n}">{n}（{index["registry"][k]}）</option>' for k,n in labels.items())
    doc=(DIR/"reader.html").read_text("utf8")
    for k,v in dict(STUDY=chapter,RECORDS="\n".join(summary),OPTIONS=options).items():
        assert doc.count("<!--"+k+"-->")==1
        doc=doc.replace("<!--"+k+"-->",v)
    (PUBLIC/"index.html").write_text(doc,encoding="utf8",newline="\n")
    print("Rendered",len(doc),len(rows))


def pack():
    filename=PUBLIC/"association-results.zip"
    paths=[f for f in PUBLIC.iterdir() if f.is_file() and f!=filename]
    # Include readable sources for numbers in the packet. The full research paths remain in the local version.
    with ZipFile(filename,"w") as z:
        def write(name,data):
            z.writestr(ZipInfo(name,(2026,12,17,0,0,0)),data,compress_type=ZIP_DEFLATED)
        for f in paths:
            body=f.read_bytes()
            if f.suffix in (".md",".html"):
                def fix(m):
                    path=m[0]
                    if path.startswith("../../benchmarks/") and (PUBLIC/path).is_file():
                        return "sources/"+Path(path).name+".json"
                    if path.startswith("../../runs/") and (PUBLIC/path).is_file():
                        return "checks/"+Path(path).name
                    if path.startswith("../../scripts/"):
                        return "method.md"
                    return path
                body=re.sub(r'\.\./\.\./(?:benchmarks|runs|scripts)/[^"<>)\s]+',fix,body.decode()).encode()
            write(f.name,body)
        write("method.md",(DIR/"README.md").read_bytes())
        for name in ("design.json","new_files.json","flash.json","v1-audit.json","results.json","threshold.json","balance.json"):
            write("checks/"+name,(WORK/name).read_bytes())
        # No private logs or outdated scores in the portable classroom copy. Use per-file audit notes.
        for r in table(PUBLIC/"catalog.csv"):
            summary={k:r[k] for k in ("code","use","name","source","reason","audit","sha256")}
            summary["data"]=[x for x in read(WORK/"final-quality.json")["rows"] if x["code"]==r["code"]]
            write("sources/"+Path(r["source"]).name+".json",json.dumps(summary,ensure_ascii=False,indent=2).encode())
    with ZipFile(filename) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        for name in ("index.html","report.md"):
            doc=z.read(name).decode()
            links=re.findall('href="([^"]+)"',doc) if name.endswith("html") else re.findall(r"\]\(([^)]+)\)",doc)
            assert all(v.startswith(("#","data:")) or v in z.namelist() for v in links),set(links)-set(z.namelist())
    print("Packet",len(paths),filename.stat().st_size)


def seal():
    t=perf_counter()
    valid=validate()
    result=read(WORK/"results.json")
    qa=read(WORK/"final-quality.json")
    assert read(WORK/"balance.json")["checks"]["identical"]==6600
    roots=[WORK,DIR,PUBLIC]
    source=[p for folder in roots for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    source.extend(ROOT/f for f in valid["input"])
    source.extend(ROOT/k for k in SNAP["supplement"])
    source.extend(ROOT/r["path"] for r in OLD)
    source.extend([ROOT/"tests/test_association_final.py"])
    for item in ("supplement","flash","public-seen","public-new"):
        d=read(WORK/(item+".json"))
        for k in ("sources","checksums","inputs"):
            source.extend(ROOT/name for name in d.get(k,{}))
    for p in ("association_final","companion_study","v1_study","session_return","workflow_trial","trace_holdout"):
        source.extend((ROOT/"scripts"/p).glob("*.py"))
    desc="固定 50 份目录、600 个配对。共同使用 0 至 10 次，目标前三命中从 19.50% 升到 56.67%。强化另一搭档后为 6.00%。更换脚本时，通用边权第 9 次反超，V1 单角色第 3 次改选。受控机制测试。"
    data=dict(name="动态关联专项实验和历史结果复核",scope=desc,status="complete",done=now(),seconds=perf_counter()-t,
        root=WORK.relative_to(ROOT).as_posix(),output=PUBLIC.relative_to(ROOT).as_posix(),method=valid,
        results=result,diagnostic=read(WORK/"threshold.json"),countercheck=read(WORK/"balance.json"),
        previous_estimate_withdrawn=read(WORK/"first-diagnosis/withdrawn.json"),quality=qa,
        extra=read(WORK/"supplement.json"),usage=dict(input_tokens=0,output_tokens=0,api_cny=0,
            gpu_seconds=0,model_calls=0,embedding_calls=0,scope="Only the new offline experiment and verification. "
            "Historical costs stay separate. CPU time recorded per stage."),
        artifacts=files(source))
    receipt(RESULT,data)
    record=dict(name=data["name"],scope=desc,path=RESULT.relative_to(ROOT).as_posix(),sha256=sha(RESULT),hash_field="artifacts")
    current=read(INDEX)
    summary={r["code"]:r for r in table(PUBLIC/"catalog.csv")}
    just_reviewed={r["path"] for r in OLD}
    assert all((ROOT/k).is_file() for k in just_reviewed)
    # Keep historical paths and digests so existing verification tools continue to traverse every receipt.
    # Only approved endpoint information is printed, never an obsolete or failed score.
    allowed={
        "R01":"固定格式项目日志回归，1,490 天原文可还原。统一读取 293/600，原生规划 561/600。只测已知语法。",
        "R02":"已见日记同题对照，LightMem 原分段 87/600，补齐分段 103/600。已隔离失效的整段抽取分支。",
        "R05":"原生规划 561/600，局部衰减 559/600。差值区间跨零，模拟任务。",
        "R06":"独立 24 仓库，已见文件 Hit@3 63.09% → 66.69%。新增路径按活动窗口定义，46.17% → 55.08%。",
        "R35":"已知任务的工作区末次首选，动态 3,393/3,844，频率 3,374/3,844。",
        "R41":"两部剧动态 54/121，静态 49/121。117 个问题与训练历史题面重合。",
        "R43":"闭集工具首选，动态 373/455，内容 376/455。无显著提高。",
        "R55":"三对话 Flash 匿名语义判分，静态项目与 LightMem 都为 60/96，A-MEM 为 46/96。各自原生流程。",
        "R58":"LightMem 三类 120 题机器判分，宏平均 46.67%。含半分，只报单系统。",
        "R68":"中文 36 题的多顺序复核，静态 60.19%，动态 60.65%，差值区间跨零。"}
    original={r["path"]:r for r in current["records"]}
    history=[]
    for i,r in enumerate(OLD):
        k=f"R{i+1:02d}"
        assert original[r["path"]]["sha256"]==r["sha256"]
        item=summary[k]
        history.append({**r,"name":"["+item["use"]+" "+k+"] "+r["name"],
                        "scope":allowed.get(k,item["reason"]),"review":item["reason"]})
    history.sort(key=lambda row:["保留","限定","专题","诊断","存档","隔离"].index(row["name"][1:3]))
    current["records"]=[record,*[r for r in current["records"] if r["path"] not in just_reviewed|{record["path"]}],*history]
    current["as_of"]=now()[:10]
    current["review_20261217"]=dict(report="output/association-final/index.html",register="output/association-final/catalog.csv",
           used="output/association-final/validated.csv",prior_metadata="runs/association-final-20261217/source-snapshot.json")
    target=INDEX.with_suffix(".final.tmp")
    with target.open("x",encoding="utf8",newline="\n") as f:
        json.dump(current,f,ensure_ascii=False,indent=2)
        f.write("\n")
    assert read(target)==current
    target.replace(INDEX)
    print(record["sha256"],len(data["artifacts"]))


if __name__=="__main__":
    import sys
    assert __debug__
    {"build":build_html,"pack":pack,"seal":seal}[sys.argv[1]]()
