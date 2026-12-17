"""Seal the replication separately, including raw accounting and every rejected row."""
from pathlib import Path
import json
from scripts.v1_study.common import RUN,ROOT,EXP,READER,SRC,read,now,receipt,files,sha
from .ingest import HERE,OUT,verify
from .report import PUBLIC,project_data

INDEX=EXP.parent/"current-results.json"
RESULT=EXP/"agent-v1-diary-replay-20261216.json"


def collect(directory):
    return [p for p in directory.rglob("*") if p.is_file() and "__pycache__" not in p.parts]


def archive():
    cfg=verify()
    summary,ledger,rows=project_data()
    checked=read(OUT/"audit.json")
    assert checked["verified"]==2400 and len(rows)==6
    d,t,l,c=rows[:4]
    scope=(f"同一份日记和选项读取。V1 新日记适配 {d['correct']}/600，LightMem 原分段 {l['correct']}/600，"
           f"补齐 {c['correct']}/600。日记 V1 有 {checked['no_registration']} 段历史没有登记成功的任务。"
           f"结构化 V1 复跑 {t['correct']}/600。日记和结构化 V1 的逻辑 4B token 为 "
           f"{d['total_tokens']:,} 和 {t['total_tokens']:,}。")
    evidence=[*(ROOT/p for p in cfg["frozen"]),READER,SRC/"common.py",SRC/"account.py",
             RUN/"matched/raw.jsonl",RUN/"independent-front/raw.jsonl",RUN/"lightmem/archived.tar.gz",
             RUN/"lightmem-covered/archived.tar.gz",RUN/"costs.json",RUN/"protocol.json",
             EXP/"agent-replay-start-20261216.json",*collect(OUT),*collect(HERE),*collect(PUBLIC)]
    data=dict(done=now(),status="complete",scope=scope,policy=cfg,location=OUT.relative_to(ROOT).as_posix(),
              summary=rows,decisions=summary,account=ledger,audit=checked,
              original_check=read(OUT/"recount-original/summary.json"),fresh_check=read(OUT/"recount-fresh/summary.json"),
              artifacts=files(evidence))
    receipt(RESULT,data)
    item=dict(name="V1 复跑 / 日记同源建库与 token 复算",scope=scope,
              path=RESULT.relative_to(ROOT).as_posix(),sha256=sha(RESULT),hash_field="artifacts")
    index=read(INDEX)
    index["records"]=[item]+[r for r in index["records"] if r["path"]!=item["path"]]
    index["as_of"]=now()[:10]
    temp=INDEX.with_suffix(".replay.tmp")
    with temp.open("x",encoding="utf8",newline="\n") as f:
        json.dump(index,f,ensure_ascii=False,indent=2)
        f.write("\n")
    assert read(temp)==index
    temp.replace(INDEX)
    print(scope,len(data["artifacts"]),item["sha256"])


if __name__=="__main__":
    assert __debug__
    archive()
