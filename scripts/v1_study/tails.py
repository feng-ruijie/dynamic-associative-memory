"""Read-only diagnostics on late stopping. Never stop, rewrite or resubmit generated content."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import json
from .common import RUN, now, sha, read, receipt, files
from .lm_audit import Logs

OUT=RUN/"snapshots"


def scan(data, *, arm, part, phase):
    rows=[]
    for block in map(json.loads,data.splitlines()):
        caps=[]
        for record in block["rows"]:
            if record["finish"]!="length":
                continue
            tokens=record["raw_ids"]
            assert record["output_tokens"]==len(tokens)==block["limit"]
            repeat=next((p for p in range(1,401) if tokens[-400:]==tokens[-400-p:-p]),None)
            tail=0
            if repeat:
                for offset in range(1,len(tokens)-repeat+1):
                    if tokens[-offset]!=tokens[-offset-repeat]:
                        break
                    tail+=1
            caps.append(dict(key=record["key"],input_tokens=record["input_tokens"],
                  output_tokens=len(tokens),period=repeat,matched_tail=tail,
                  unique_last_thousand=len(set(tokens[-1000:]))))
        rows.append(dict(arm=arm,part=part,phase=phase,done=block["done"],seconds=block["seconds"],
                calls=len(block["rows"]),input_tokens=sum(r["input_tokens"] for r in block["rows"]),
                output_tokens=sum(r["output_tokens"] for r in block["rows"]),
                max_output=max(r["output_tokens"] for r in block["rows"]),caps=caps))
    return rows


def summarize(rows):
    summary=Counter()
    for row in rows:
        summary.update(batches=1,calls=row["calls"],input_tokens=row["input_tokens"],output_tokens=row["output_tokens"],
                       caps=len(row["caps"]),seconds=row["seconds"],batches_with_cap=int(bool(row["caps"])),
                       seconds_with_cap=row["seconds"] if row["caps"] else 0.,
                       tails_with_period=sum(r["period"] is not None for r in row["caps"]))
    return summary


def run(*, snapshot):
    t=perf_counter()
    rows=[]
    inputs=[]
    if snapshot:
        p=OUT/"primary-36.jsonl"
        inputs.append(p)
        rows=scan(p.read_bytes(),arm="lightmem",part="part-000",phase="extract")
        assert sum(b["calls"] for b in rows)==36
    else:
        for arm in ("lightmem","lightmem-covered"):
            folder=RUN/arm
            log=Logs(folder)
            inputs.append(folder/"archived.tar.gz")
            if arm=="lightmem":
                assert log.data["part-000/extract.jsonl"].startswith((OUT/"primary-36.jsonl").read_bytes())
            for block in log.finished["parts"]:
                for phase in ("extract","update"):
                    name=block["name"]+"/"+phase+("-extra" if arm.endswith("covered") else "")+".jsonl"
                    rows.extend(scan(log.data.get(name,b""),arm=arm,part=block["name"],phase=phase))
            z=summarize([b for b in rows if b["arm"]==arm])
            cost=read(folder/"audit.json")["physical"]
            for k in ("input_tokens","output_tokens","calls","caps"):
                assert cost[k]==z[k]
    total=summarize(rows)
    receipt(OUT/("primary-36.json" if snapshot else "tails.json"),dict(
         done=now(),seconds=perf_counter()-t,status="interim" if snapshot else "complete",
         config="Qwen3.5-4B, BF16, greedy, no thinking, LightMem metadata/update generation, limit 16000.",
         total=total,items=rows,source=files([*inputs,Path(__file__)]),
         measure="Only new physical generations. For a capped output, find the smallest period of the last "
                 "400 token IDs, testing offsets 1 through 400. No content-dependent intervention. "
                 "Elapsed time of a batch with a cap includes all other sequences and prompt processing."))
    print(total)


if __name__=="__main__":
    import sys
    assert __debug__
    run(snapshot="--snapshot" in sys.argv)
