"""UTF-8 JSONL project-journal import for a trusted host. No generation or tool execution."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

from . import AgentMemory
from .diary import DiaryError, Entry, parse_diary


def entries(records):
    for n,row in enumerate(records,1):
        if not isinstance(row,dict) or not isinstance(row.get("content"),str):
            raise DiaryError(f"Entry {n} requires text content")
        if ("time" in row)==("stamp" in row):
            raise DiaryError(f"Entry {n} requires time or stamp")
        if "time" in row:
            yield Entry(row.get("key",str(row["time"])),row["time"],row["content"])
        else:
            yield Entry.stamped(row.get("key",row["stamp"]),row["stamp"],row["content"])


def run(args, source):
    rows=list(entries(json.loads(line) for line in source if line.strip()))
    if not rows:
        raise DiaryError("Empty file")
    if args.prompts and args.receipts:
        raise DiaryError("Use --prompts or --receipts separately")
    with AgentMemory(args.db,args.owner,offset_minutes=args.offset) as memory:
        prior=memory.snapshot(args.project,before=rows[0].time)
        plan=parse_diary(args.project,rows,stream=args.stream,known_tasks=prior.visible)
        if args.prompts:
            return dict(questions=plan.instructions,inserted=0)
        replies={}
        if args.receipts:
            for line in args.receipts.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                r=json.loads(line)
                if r["id"] in replies or type(r["finished"]) is not bool:
                    raise DiaryError("Invalid or duplicate preference receipt")
                replies[r["id"]]=(r["text"],r["finished"])
        else:
            replies={k:("U",True) for k in plan.instructions}
        changes=plan.resolve(replies)
        count=memory.record_batch(changes)
        return dict(entries=len(rows),events=len(changes),inserted=count,
                    kinds=Counter(v["kind"] for v in changes),
                    needs_review=[e["id"] for e in changes if e.get("op") in ("invalid","unclear")])


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--owner",required=True)
    parser.add_argument("--project",required=True)
    parser.add_argument("--db",required=True)
    parser.add_argument("--offset",type=int,default=0)
    parser.add_argument("--stream",default="journal")
    parser.add_argument("--prompts",action="store_true",help="Output pending preference questions without appending")
    parser.add_argument("--receipts",type=Path,help="JSONL entries with id, text and finished")
    parser.add_argument("file",type=Path)
    args=parser.parse_args()
    try:
        with args.file.open(encoding="utf-8-sig") as f:
            result=run(args,f)
    except (ValueError,TypeError,KeyError,OSError) as err:
        parser.error(str(err))
    print(json.dumps(result,ensure_ascii=True))


if __name__=="__main__":
    main()
