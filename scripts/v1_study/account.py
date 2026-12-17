"""Separate physical work from attribution of shared calls to logical systems."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from .common import RUN, read, now, sha, receipt, verify_reader
from .lm_audit import Logs


FIELDS = ("calls", "input_tokens", "output_tokens", "caps")
ARMS = ("lightmem", "lightmem-covered")


def subtotal(*items):
    result = {field:sum(row[field] for row in items) for field in FIELDS}
    result["total_tokens"] = result["input_tokens"] + result["output_tokens"]
    return result


def reader(name):
    root = RUN/name
    rows, cost = verify_reader(root)
    tasks = read(root/"evidence.json")
    assert len(tasks)==len(rows)
    groups = defaultdict(Counter)
    for item in tasks:
        row = rows[item["job"]]
        groups[item["method"]].update(calls=1, input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"], caps=int(row["finish"]=="length"))
    stats = {label:subtotal({k:v[k] for k in FIELDS}) for label,v in groups.items()}
    totals = subtotal(*stats.values())
    record = cost["receipt"]
    assert totals["calls"]==record["n"]
    assert all(totals[k]==record[k] for k in FIELDS[1:])
    return dict(**totals, parts=stats, wall_seconds=record["seconds"], generate_seconds=cost["generate_seconds"],
                max_input=cost["max_input"],max_output=cost["max_output"],limit=cost["lock"]["max_new_tokens"],
                raw=record["raw"],config=record["lock"])


def writer(name):
    summary = read(RUN/name/"audit.json")
    log = Logs(RUN/name)
    physical = summary["physical"]
    logical = summary["logical"]
    details = {}
    for phase in ("extract","update"):
        groups = [block[phase] for block in log.finished["parts"]]
        added = [item.get("generated",item) for item in groups]
        details[phase] = dict(logical=subtotal(*groups),physical=subtotal(*added),
                  max_input_generated=max(g["max_input"] for g in added),
                  max_output_generated=max(g["max_output"] for g in added),
                  generate_seconds=sum(g["generation_seconds"] for g in added))
    assert subtotal(*(d["logical"] for d in details.values()))==subtotal(logical)
    assert subtotal(*(d["physical"] for d in details.values()))==subtotal(physical)
    return dict(**subtotal(physical),logical=subtotal(logical),parts=details,
           wall_seconds=summary["elapsed"],generate_seconds=physical["seconds_generating"],
           limit=summary["protocol"]["config"]["writer_limit"],archive=summary["archive"],
           reused=logical["calls"]-physical["calls"],timing=summary["statistics"])


def ledger():
    t = perf_counter()
    prior = read(RUN/"continuation/verified.json")["added"]
    current = dict(continuation=dict(**subtotal({**prior,"calls":prior["n"]}),
                       wall_seconds=prior["runtime_seconds"],generate_seconds=prior["seconds_generating"],
                       config=prior["lock"],excluded=2688))
    for name in ("intent-dev","intent-regression","intent-transfer","calibration-front","independent-front","matched"):
        current[name] = reader(name)
    for name in ("lm-dev","lm-cover-dev",*ARMS):
        current[name] = writer(name)
    vectors = {stage:read(RUN/stage/"vector.done.json") for stage in ("development","calibration","independent")}
    total = subtotal(*current.values())
    common = current["independent-front"]["parts"]
    front = common["intent"]
    assert front["calls"]==600 and common["edit"]["calls"]==248
    readers = current["matched"]["parts"]
    systems = {"native_agent":dict(writer=common["edit"],intent=front,total=subtotal(common["edit"],front))}
    for arm, record in readers.items():
        writer_id = ({"lightmem":"lightmem","lightmem_60":"lightmem","lightmem_covered":"lightmem-covered",
                      "covered_60":"lightmem-covered"}).get(arm)
        build = current[writer_id]["logical"] if writer_id else subtotal()
        # The V1 evidence selector reads raw scope text by view; the actual V1 study
        # constructed its journal using all 248 parsed edits. Include these calls.
        if arm == "v1_evidence":
            build = common["edit"]
        systems[arm] = dict(writer=build,intent=front,reader=record,total=subtotal(build,front,record),
                            evidence_and_reader_only=subtotal(build,record))
    score = read(RUN/"matched/report.json")
    assert all(current["matched"]["parts"][k]["input_tokens"]==v["input_tokens"] and
               current["matched"]["parts"][k]["output_tokens"]==v["output_tokens"]
               for k,v in score["arms"].items())
    result = dict(done=now(),seconds=perf_counter()-t,source=sha(Path(__file__)),
              physical=current,all_llm=total,vectors=vectors,embedding_inputs=sum(v["input_tokens"] for v in vectors.values()),
              logical_600=systems,sql=read(RUN/"independent/native/summary.json")["timing"],
              api_cny=0,hardware_cost_cny=None,model="Qwen3.5-4B",precision="BF16",
              scope="Actual generated input/output token counts use the same tokenizer including chat overhead, "
               "no left padding, stop token counted if returned. Only new continuations counted. Shared prompts "
               "are reused one-to-one within the same history before parsing. Physical charged once, logical counts "
               "include all required calls per arm. Logical totals must never be summed. Wall times overlap. "
               "Qwen embeddings reported separately. LLMLingua-2 and MiniLM encoder tokens were not metered, "
               "their runtime is included in observed wall times. No API billing; hardware costs unknown.")
    receipt(RUN/"costs.json",result)
    print("Physical generation",total)
    for system, row in systems.items():
        print(system,row["total"])


if __name__=="__main__":
    assert __debug__
    ledger()
