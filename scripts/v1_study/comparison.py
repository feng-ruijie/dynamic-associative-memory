"""Side-by-side review of all frozen responses. Never choose or change an answer."""
from __future__ import annotations

import csv
import io
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from .common import RUN, ROOT, SRC, now, verify_reader, read, sha, receipt, files, encode
from .diary import query_text
from .freeze import verify
from .measures import records
from .paper import READERS
from .recall import display_options, options

OUT = ROOT / "output/v1"
MAIN = "v1_evidence"
ARMS = (MAIN, "lightmem", "lightmem_covered", "lightmem_60", "covered_60",
        "semantic_evidence", "recent_evidence", "full_journal")
KINDS = dict(weak="弱线索接续",switch="同页换标签",drift="习惯切换",
             scope="偏好与期限",path="材料联用",uncertain="需要追问")
BASE = RUN / "matched"


def unique_pairs(items):
    decoded = dict(items)
    if len(decoded) != len(items):
        raise ValueError("Duplicate key")
    return decoded


def parse_pick(row, choices):
    """Recompute a second time from raw text, with no answer repair."""
    try:
        obj = json.loads(row["output"], object_pairs_hook=unique_pairs)
    except (ValueError,TypeError):
        return None
    if (row["finish"] != "eos" or type(obj) is not dict or set(obj) != {"pick"}
        or type(obj["pick"]) is not str or obj["pick"] not in choices):
        return None
    return obj["pick"]


def collect():
    config = verify()
    assert set(config["external"]) == set(ARMS)
    raw, metadata = verify_reader(BASE)
    for key in ("dtype","config","tokenizer","model","attention","weights"):
        assert metadata["environment"][key] == read(RUN/"independent-front/environment-0.json")[key]
    assert metadata["environment"]["accelerator"] == read(RUN/"independent-front/environment-0.json")["accelerator"]
    report = read(BASE/"report.json")
    assert report["output"] == sha(BASE/"details.json")
    scores = {r["id"]:r for r in read(BASE/"details.json")}
    packed = {r["job"]:r for r in read(BASE/"packing.json")}
    jobs = {r["key"]:r["user"] for r in read(BASE/"jobs.json")["tasks"]}
    expected = read(BASE/"options.json")
    all_annotations = []
    memory_texts, lookup = [], {}
    used = set()
    cases, truth = records("independent")
    labels = {z["id"]:z for world in truth for z in world["questions"]}
    assert len(labels) == len(scores) == len(expected) == 600
    missing = {r["id"]:len(r["missing"]) for r in read(RUN/"lightmem/index.json")}
    for c in cases:
        for q in c["queries"]:
            qid = q["id"]
            r = scores[qid]
            y = labels[qid]
            table = options(c,q)
            assert r["case"] == c["id"] and table == expected[qid]
            # Unique target option is reconstructed using labels only after locking every response.
            target, = [i for i,entry in table.items()
                       if entry == dict(task=y["target"],materials=y["materials"])]
            opts = display_options(c,table)
            option_text = dict(s.split("  ",1) for s in opts.splitlines())
            query = query_text(c,q)
            suffix = "\n候选 / Options\n"+opts+"\n当前请求 / Request\n"+query+"\n只返回含 pick 字段的 JSON 对象。"
            prefix = "历史记忆 / Records\n"
            decision = {}
            for method in ARMS:
                model_result = r["decisions"][method]
                job = model_result["job"]
                assert job not in used
                used.add(job)
                prompt = jobs[job]
                assert prompt.startswith(prefix) and prompt.endswith(suffix)
                text = prompt[len(prefix):-len(suffix)]
                if text not in lookup:
                    lookup[text] = len(memory_texts)
                    memory_texts.append(text)
                choice = parse_pick(raw[job],table)
                assert r["scores"][method]["exact_memory"] == (choice == target)
                assert model_result["choice"] == table.get(choice)
                decision[method] = dict(pick=choice,correct=choice==target,record=lookup[text],raw=raw[job]["output"],
                        finish=raw[job]["finish"],tokens=packed[job]["tokens"],used=packed[job]["used"],
                        skipped=packed[job]["omitted_for_length"],input=raw[job]["input_tokens"],output=raw[job]["output_tokens"])
            all_annotations.append(dict(id=qid,project=q["project"],world=r["world"],cluster=r["cluster"],
                    days=r["days"],language=r["language"],kind=r["kind"],query=query,target=target,options=option_text,
                    missed=missing[c["id"]],methods=decision))
    assert len(used) == len(raw) == 4800
    for arm in ARMS:
        assert sum(r["methods"][arm]["correct"] for r in all_annotations) == report["panels"]["all"]["methods"][arm]["exact_memory"]
    return all_annotations, memory_texts


def pairs(rows, other):
    counts=Counter()
    for r in rows:
        a,b=(r["methods"][k]["correct"] for k in (MAIN,other))
        counts.update(n=1,both=int(a and b),v1_only=int(a and not b),other_only=int(b and not a),
                      neither=int(not a and not b))
    assert counts["n"]==sum(counts[k] for k in ("v1_only","other_only","both","neither"))
    return counts


def write_csv(filename,rows):
    body=io.StringIO(newline="")
    writer=csv.DictWriter(body,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    filename.write_bytes(body.getvalue().encode("utf-8-sig"))


def main():
    started=perf_counter()
    rows,texts=collect()
    report=read(BASE/"report.json")
    costs=read(RUN/"costs.json")["logical_600"]
    exposure=read(BASE/"exposure-summary.json")
    groups={"all":rows,"resolvable":[r for r in rows if r["kind"]!="uncertain"],
            "intact":[r for r in rows if not r["missed"]],"missed_days":[r for r in rows if r["missed"]]}
    for k in KINDS:
        groups[k]=[r for r in rows if r["kind"]==k]
    pivot={k:{arm:pairs(group,arm) for arm in ARMS[1:]} for k,group in groups.items()}
    summary=[]
    for arm in ARMS:
        arm_cost=costs[arm]
        results=report["panels"]["all"]["methods"][arm]
        coverage=exposure["groups"]["all"][arm]
        if arm!=MAIN:
            effect=report["effects"][MAIN+"-"+arm]["exact_memory"]
            assert (effect["wins"],effect["losses"])==(pivot["all"][arm]["v1_only"],pivot["all"][arm]["other_only"])
        summary.append(dict(method=arm,name=READERS[arm],queries=len(rows),memory_hits=results["exact_memory"],
                memory_percent=round(results["exact_memory"]/6,4),plan_hits=results["correct"],errors=results["wrong"],
                extra_asks=results["extra"],invalid=results["invalid"],asked=report["arms"][arm]["explicit_asks"],
                **{k:report["panels"]["kind/"+k]["methods"][arm]["exact_memory"] for k in KINDS},
                mean_evidence_tokens=round(coverage["tokens"]/len(rows),3),queries_omitting_for_length=coverage["missing_budget"],
                writer_tokens=arm_cost["writer"]["total_tokens"],intent_tokens=arm_cost["intent"]["total_tokens"],
                reader_tokens=arm_cost["reader"]["total_tokens"],input_tokens=arm_cost["total"]["input_tokens"],
                output_tokens=arm_cost["total"]["output_tokens"],total_tokens=arm_cost["total"]["total_tokens"]))
    for arm in ("lightmem","lightmem_covered"):
        assert pivot["intact"][arm]["n"]==372 and pivot["missed_days"][arm]["n"]==228
    answers=[dict(query_id=r["id"],project=r["project"],world=r["world"],kind=r["kind"],language=r["language"],
             days=r["days"],gold=r["target"],**{a:r["methods"][a]["pick"] or "INVALID" for a in ARMS}) for r in rows]
    costs_by_arm={r["method"]:r["total_tokens"] for r in summary}
    compared=dict(methods=READERS,kinds=KINDS,arms=ARMS,rows=rows,texts=texts,costs=costs_by_arm,
                  writers={r["method"]:r["writer_tokens"] for r in summary})
    template=(SRC/"comparison.html").read_text(encoding="utf8")
    assert template.count("<!--DATA-->")==1
    payload=encode(compared).replace("<","\\u003c")
    page=OUT/"comparison.html"
    page.write_text(template.replace("<!--DATA-->",payload),encoding="utf8",newline="\n")
    write_csv(OUT/"comparison.csv",summary)
    write_csv(OUT/"picks.csv",answers)
    note=("Paired memory-choice outcomes, not the native V1 planner. Match either the task, all three "
          "resource IDs or explicit clarification. All raw responses parsed independently and matched "
          "against the original scorer. No newly generated answers. Subsets are descriptive.")
    receipt(BASE/"comparison.json",dict(done=now(),seconds=perf_counter()-started,
         data=files([BASE/(s+".json") for s in ("report","details","jobs","packing","options","exposure-summary")]+
            [BASE/"raw.jsonl",RUN/"costs.json",SRC/"comparison.html",Path(__file__)]),
         exports=files([page,OUT/"comparison.csv",OUT/"picks.csv"]),paired=pivot,summary=summary,
         verification=dict(calls=0,input_tokens=0,output_tokens=0,api_cny=0,answers=4800),note=note))
    print(pivot["all"]["lightmem"],pivot["all"]["lightmem_covered"],len(texts))


if __name__=="__main__":
    assert __debug__
    main()
