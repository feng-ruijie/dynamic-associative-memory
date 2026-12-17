"""Secondary, paired diagnostics. No changes to any answer, threshold or score."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from associative_memory.v1 import normalized_plan
from .common import RUN, read, now, sha, receipt, save
from .freeze import verify
from .measures import paired, strict, summarize, records
from .recall import options


def diagnose(*, matched=False):
    start = perf_counter()
    verify()
    cases, answers = records("independent")
    output = RUN / ("matched" if matched else "independent/native")
    base = read(output/("report.json" if matched else "summary.json"))
    assert sha(output/"details.json") == base["output" if matched else "outputs"]
    rows = read(output/"details.json")
    methods = list(base["panels"]["all"]["methods"])
    assert summarize(rows,methods)["all"]==base["panels"]["all"]
    by_id = {r["id"]:r for r in rows}
    assert len(rows)==len(by_id)==600
    source, targets, roster = {},{},{}
    for case, label in zip(cases,answers,strict=True):
        assert case["id"]==label["id"]
        for q in case["queries"]:
            source[q["id"]] = {k:v for k,v in q.items() if k!="id"}
            roster[q["id"]] = options(case,q)
        for y in label["questions"]:
            targets[y["id"]] = y
            row = by_id[y["id"]]
            assert row["kind"]==y["kind"]
            row["distribution"] = label["distribution"]
    assert set(source)==set(targets)==set(by_id)
    methods = sorted(methods)
    paired_rows = defaultdict(list)
    errors = defaultdict(Counter)
    names = defaultdict(Counter)
    def plan(row,name):
        if matched:
            return row["decisions"][name]["plan"]
        return (row["main"] if name=="v1" else row["alternatives"][name])["plan"]
    for row in rows:
        paired_rows[(row["cluster"],row["kind"])].append(row)
        for m in methods:
            p = plan(row,m)
            metrics = row["scores"][m]
            names[m][p["action"] if p else "invalid"] += 1
            if not metrics["correct"]:
                errors[m][p["action"] if p else "invalid"] += 1
            if not matched:
                assert bool(metrics["correct"])==strict(normalized_plan(p),targets[row["id"]]["plan"])
    counts = defaultdict(Counter)
    paired_cases = []
    for (cluster,kind), pair in sorted(paired_rows.items()):
        a,b = sorted(pair,key=lambda r:r["world"])
        assert (a["world"],b["world"])==(0,1)
        i,j = a["id"],b["id"]
        assert source[i]==source[j] and roster[i]==roster[j]
        opposite = targets[i]["plan"]!=targets[j]["plan"]
        assert opposite==(kind!="uncertain")
        d = {}
        for m in methods:
            p,r = plan(a,m),plan(b,m)
            def comparable(v):
                return normalized_plan(v) if v else None
            differs = not strict(comparable(p),comparable(r))
            correct = a["scores"][m]["correct"]+b["scores"][m]["correct"]
            exact = a["scores"][m]["exact_memory"]+b["scores"][m]["exact_memory"]
            diff = dict(pairs=1,different=int(differs),both=int(correct==2),neither=int(correct==0),
                        one=int(correct==1),both_memory=int(exact==2))
            category = "different_target" if opposite else "same_unknown"
            counts[category+"/"+m].update(diff)
            if opposite and correct==2:
                assert differs
            d[m] = diff
        paired_cases.append(dict(cluster=cluster,kind=kind,ids=[i,j],opposite=opposite,details=d))
    assert len(paired_cases)==300
    save(output/"pair-checks.json",paired_cases)
    subsets = {k:summarize([r for r in rows if r["distribution"]==k],methods)["all"]
               for k in ("regular","irregular")}
    partial = {}
    a = "v1_evidence" if matched else "v1"
    b = "lightmem" if matched else "decay"
    for group in ("weak","switch","path","drift","scope","uncertain","resolvable","all"):
        sub = [r for r in rows if group=="all" or r["kind"]==group
               or (group=="resolvable" and r["kind"]!="uncertain")]
        partial[group] = {k:paired(sub,a,b,k) for k in ("correct","wrong","extra","exact_memory","cost")}
    result = dict(done=now(),seconds=perf_counter()-start,script=sha(Path(__file__)),matched=matched,
               input=sha(output/"details.json"),output=sha(output/"pair-checks.json"),subsets=subsets,
               by_pair=counts,actions=names,mistakes=errors,contrast=partial,reference=[a,b],
               caveat="Secondary diagnostics only. Identical question, time, configuration and answer options "
                      "in each pair. 250 of 300 pairs require different plans. Other 50 expect clarification "
                      "in both worlds. Correct both is a paired plan test, not a per-question rate.",
               calls=0,input_tokens=0,output_tokens=0,api_cny=0)
    receipt(output/"contrast.json",result)
    for name in (a,b):
        print(name,dict(counts["different_target/"+name]),dict(errors[name]),
              [subsets[k]["methods"][name]["correct"] for k in subsets])


if __name__=="__main__":
    import sys
    assert __debug__
    diagnose(matched="--matched" in sys.argv)
