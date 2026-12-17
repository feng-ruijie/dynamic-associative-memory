"""Post-hoc matched-reader diagnostics, computed from exactly the delivered requests and saved replies."""
from collections import Counter,defaultdict
from pathlib import Path
import re
from time import perf_counter

from .common import RUN,read,save,receipt,sha,files,now,verify_reader
from .measures import records
from .recall import ARMS, K, BUDGET, SYSTEM, options, display_options, length
from .diary import query_text


def run():
    t=perf_counter()
    root=RUN/"matched"
    report=read(root/"report.json")
    assert report["output"]==sha(root/"details.json")
    history={r["id"]:r for r in read(RUN/"lightmem/index.json")}
    revised={r["id"]:r for r in read(RUN/"lightmem-covered/index.json")}
    assert set(history)==set(revised)
    cases,labels=records("independent")
    targets={v["id"]:v for label in labels for v in label["questions"]}
    details={r["id"]:r for r in read(root/"details.json")}
    raw,_=verify_reader(root)
    feed=read(root/"jobs.json")
    assert feed["system"]==SYSTEM
    jobs={row["key"]:row["user"] for row in feed["tasks"]}
    packing={r["job"]:r for r in read(root/"packing.json")}
    seen=set()
    by_group=defaultdict(lambda:defaultdict(Counter))
    probes=[]
    for case in cases:
        key=case["id"]
        condition="missed_days" if history[key]["missing"] else "intact"
        for q in case["queries"]:
            query=q["id"]
            row=details[query]
            expected=targets[query]
            table=options(case,q)
            option=display_options(case,table)
            suffix="\n候选 / Options\n"+option+"\n当前请求 / Request\n"+query_text(case,q)+"\n只返回含 pick 字段的 JSON 对象。"
            prefix="历史记忆 / Records\n"
            identifiers=list(expected["materials"].values()) or ([expected["target"]] if expected["target"] else [])
            full={}
            evidence={}
            for method in ARMS:
                code=row["decisions"][method]["job"]
                assert code not in seen
                seen.add(code)
                prompt=jobs[code]
                assert prompt.startswith(prefix) and prompt.endswith(suffix)
                body=prompt[len(prefix):-len(suffix)]
                evidence[method]=body
                pack=packing[code]
                measured=length(body)
                assert measured==pack["tokens"] and method==pack["method"]
                if method not in ("full_journal","lightmem_60","covered_60"):
                    assert measured<=BUDGET and pack["used"]<=K
                if method=="full_journal":
                    assert pack["used"]==pack["available"]
                wanted=[i for i in identifiers if re.search(r"(?<![a-z0-9])"+re.escape(i)+r"(?![a-z0-9])",body,re.I)]
                score=row["scores"][method]
                values=dict(n=1,correct=score["correct"],exact=score["exact_memory"],wrong=score["wrong"],
                        eligible=int(bool(identifiers)),all_ids=int(bool(identifiers) and len(wanted)==len(identifiers)),
                        tokens=measured,items=pack["used"],missing_budget=int(pack["omitted_for_length"]>0),
                        skipped=pack["omitted_for_length"],empty=int(pack["used"]==0))
                for group in ("all",condition,condition+"/"+case["lang"],"kind/"+expected["kind"]):
                    by_group[group][method].update(values)
                full[method]=dict(code=code,present=wanted,**values)
            same=evidence["lightmem"]==evidence["lightmem_covered"]
            a,b=(full[k]["code"] for k in ("lightmem","lightmem_covered"))
            same_output=raw[a]["raw_ids"]==raw[b]["raw_ids"]
            probes.append(dict(case=key,id=query,group=condition,missing_days=len(history[key]["missing"]),
             revised_missing_days=len(revised[key]["missing"]),expected_identifiers=identifiers,arms=full,
             same_bounded_evidence=same,same_output=same_output))
    assert len(seen)==len(raw)==4800
    counts={group:dict(total=sum(r["group"]==group for r in probes),
                   identical=sum(r["group"]==group and r["same_bounded_evidence"] for r in probes),
                   discordant_output_same_input=sum(r["group"]==group and r["same_bounded_evidence"] and
                                                     not r["same_output"] for r in probes))
               for group in ("intact","missed_days")}
    save(root/"exposure.json",probes)
    receipt(root/"exposure-summary.json",dict(done=now(),seconds=perf_counter()-t,
            groups=by_group,paired=counts,raw=sha(root/"exposure.json"),
            source=files([Path(__file__),root/"jobs.json",root/"raw.jsonl",root/"packing.json",
                          root/"details.json",RUN/"lightmem/index.json",RUN/"lightmem-covered/index.json"]),
            generated_tokens=0,api_cny=0,
            note="Diagnostic only, checked after scoring. Isolate the records block from each prompt, exclude choices "
                 "and question. Check literal task ID or all three resource IDs on 500 resolvable requests. "
                 "Mention does not establish correct binding, and titles could still support an answer. "
                 "The missing-day subset is determined by the upstream pre-generation day mapping. Native vs "
                 "covered may differ in generated decisions and search tie order."))
    print(counts)
    for group in ("all","intact","missed_days"):
        print(group,{m:[z["exact"],z["all_ids"],z["n"]] for m,z in by_group[group].items()})


if __name__=="__main__":
    assert __debug__
    run()
