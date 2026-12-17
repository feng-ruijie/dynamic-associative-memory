"""Validate emergency copies of completed LightMem work and completed reader batches."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from .common import RUN, files, now, read, receipt, sha
from .lm_audit import Logs
from .batch import fingerprint

OUT = RUN/"checkpoints"


def inspect_folder(folder,primary,archive=None):
    name=folder.name
    ready=(folder/"complete.json").is_file()
    data=read(folder/"complete.json") if ready else {}
    result=dict(name=name,complete=ready,projects=[],parts={})
    for phase in ("extract","update"):
        prefix=folder/(phase+"-extra.requests.json")
        raw=folder/(phase+"-extra.jsonl")
        if prefix.exists():
            source=read(prefix)
            requests_hash=sha(prefix)
        else:
            assert not ready
            if not raw.exists() or archive is None:
                break
            remote=name+"/"+prefix.name
            source=archive.get(remote)
            requests_hash=archive.hashes[remote]
        generated={}
        if raw.exists():
            for line in raw.read_bytes().splitlines(keepends=True):
                if not line.endswith(b"\n") and not ready:
                    continue
                row=json.loads(line)
                assert row["requests"]==requests_hash
                for reply in row["rows"]:
                    assert reply["key"] not in generated
                    generated[reply["key"]]=reply
        jobs={v["key"]:v for v in source}
        assert all(r["hash"]==fingerprint(jobs[k]["messages"]) for k,r in generated.items())
        result["parts"][phase]=dict(physical=len(generated),scheduled=len(jobs))
        if ready:
            entry=data[phase]
            assert entry["generated"]["requests"]==sha(prefix)
            assert entry["generated"]["raw"]==(sha(raw) if raw.exists() else None)
            assert len(generated)==entry["fresh"]==len(source)
            assert entry==read(folder/(phase+".receipt.json"))
            queries=folder/(phase+".requests.json")
            assert sha(queries)==entry["requests"]
            original,_=primary.numeric(name,phase)
            for k,old in entry["reused_keys"].items():
                assert old.split("-")[0]==k.split("-")[0] and k not in generated
                generated[k]=original[old]
            assert len(generated)==entry["calls"]==len(read(queries))
            assert all(generated[r["key"]]["hash"]==fingerprint(r["messages"]) for r in read(queries))
    if ready:
        for p in data["projects"]:
            ident=p["id"]
            assert (folder/(ident+".plan.json")).is_file()
            assert len(read(folder/(ident+".pre.json"))["entries"])==p["pre"]
            indexed=read(folder/(ident+".post.json"))
            assert len(indexed["entries"])==p["post"] and len(indexed["queries"])==6
            result["projects"].append(ident)
        assert len(set(result["projects"]))==20
    return result


def inspect_reader(folder):
    source=RUN/"matched"
    lock=sha(source/"lock.json")
    jobs={r["key"] for r in read(source/"jobs.json")["tasks"]}
    output=[]
    for path in sorted(folder.glob("*.jsonl")):
        keys=set()
        content=path.read_bytes().splitlines(keepends=True)
        for row in content:
            if not row.endswith(b"\n"):
                break
            item=json.loads(row)
            assert item["lock"]==lock
            for record in item["rows"]:
                assert record["key"] in jobs and record["key"] not in keys
                assert len(record["raw_ids"])==record["output_tokens"]
                keys.add(record["key"])
        output.append(dict(file=path.name,confirmed=len(keys),hash=sha(path)))
    return output


def run(final=False):
    t=perf_counter()
    primary=Logs(RUN/"lightmem")
    folders=sorted((OUT/"covered").glob("part-*"))
    archive=Logs(RUN/"lightmem-covered") if final else None
    parts=[inspect_folder(p,primary,archive) for p in folders]
    copy=[p for folder in folders for p in folder.iterdir() if p.is_file()]
    done=sum(len(p["projects"]) for p in parts)
    if (OUT/"reader").exists():
        reader=inspect_reader(OUT/"reader")
        copy.extend((OUT/"reader").glob("*.jsonl"))
    else:
        reader=[]
    if final:
        prefixes=[]
        for path in copy:
            if path.suffix==".jsonl" and path.parent.name=="reader":
                assert (RUN/"matched/raw.jsonl").read_bytes().startswith(path.read_bytes())
            else:
                key=path.parent.name+"/"+path.name
                if archive.hashes[key]!=sha(path):
                    # A shutdown copy may end at an earlier committed batch.
                    assert path.suffix==".jsonl" and not (path.parent/"complete.json").exists(),path
                    content=path.read_bytes()
                    assert content.endswith(b"\n") and archive.data[key].startswith(content),path
                    prefixes.append(key)
        for f,sub in [("first-group.json","000"),("second-group.json","020"),("third-group.json","040")]:
            assert sha(RUN/"snapshots"/f)==primary.hashes["part-"+sub+"/complete.json"]
        assert primary.data["part-020/extract.jsonl"].startswith((RUN/"snapshots/part-020-progress.jsonl").read_bytes())
        receipt(OUT/"verified.json",dict(done=now(),seconds=perf_counter()-t,covered=parts,reader=reader,
                partial_batches=prefixes,
                artifacts=files([*copy,Path(__file__)]),note="Incremental copies agree with the final archives. "
                        "No extra model calls, no replacement of answers, not counted twice."))
    print(done,"covered histories",reader,[(p["name"],p["parts"]) for p in parts])


if __name__=="__main__":
    import sys
    assert __debug__
    run("--final" in sys.argv)
