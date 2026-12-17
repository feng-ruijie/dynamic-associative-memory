"""Rebuild all public feature rows from the archived paths. Independently check target visibility."""
from collections import defaultdict,Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json,math,sys
import numpy as np

from scripts.v1_study.public_data import OUT,SOURCE,REPOS,collect,cohort,extension,companion
from scripts.v1_study.public_score import validate
from scripts.v1_study.public_build import load_cases,records
from scripts.companion_study.predict import raw,rank
from scripts.v1_study.common import ROOT,read,now,sha,files,receipt
from .trial import WORK

def verify_mode(mode):
    t=perf_counter()
    registered=read(OUT/"registered.json")
    assert all(sha(ROOT/name)==digest for name,digest in registered["inputs"].items())
    old={r.casefold() for collection in (*collect.GROUPS.values(),extension.EXTRA,cohort.TEST) for r in collection}
    assert len(old)==92 and not old.intersection(r.casefold() for r in REPOS)
    active_heads=read(OUT/"models.json")
    if mode=="seen":
        assert companion.FIELDS[31:33]==("count","association")
        assert active_heads["binary"]["columns"]+[31]==active_heads["occurrences"]["columns"]
        arms=("binary","occurrences")
    else:
        active_heads=active_heads["cold"]
        arms=("static","transfer")
    ranks,_,names=validate(mode)
    spec=read(OUT/(mode+".design.json"))
    assert sha(OUT/(mode+".npz"))==spec["design"]
    with np.load(OUT/(mode+".npz")) as data:
        x,sizes=data["X"],data["sizes"].astype(int)
    for arm in arms:
        assert np.array_equal(rank(raw(x,sizes,active_heads[arm]),sizes),ranks[:,names.index(arm)])
    saved=iter(load_cases(mode))
    first=start=0
    results={}
    for repo in REPOS:
        paths=SOURCE/(collect.slug(repo)+".jsonl")
        assert sha(paths)==read(paths.with_suffix(".json"))["data"]
        logs=[json.loads(line) for line in paths.read_bytes().splitlines()]
        generated=iter(records(repo,mode))
        active={}
        all_seen=set()
        out=Counter()
        for index,(commit,timestamp,changes) in enumerate(logs):
            touched={f for op,f in changes if op!="D"}
            prior=set(active)
            usable=(touched & prior) if mode=="seen" else {f for op,f in changes if op=="A" and f not in prior}
            if usable and index>=200 and len(prior)>=10 and 1<=len(touched)<=30:
                obj,arr=next(generated)
                row=next(saved)
                assert row==obj and row["repo"]==repo and row["step"]==index and row["commit"]==commit
                assert set(row["order"])<=prior and row["seed"] not in row["order"]
                assert len(set(row["order"]))==len(row["order"])
                rule="one-file-v2" if mode=="seen" else "820155"
                number=int(sha256(f"{rule}/{repo}/{commit}".encode()).hexdigest(),16)
                seed=sorted(usable)[number%len(usable)]
                assert seed==row["seed"]
                truth=(touched-{seed})&prior
                assert truth==set(row["eligible"])
                assert np.array_equal(x[start:start+len(arr)],arr) and len(arr)==sizes[first]
                out["n"]+=1
                out["visible"]+=int(bool(truth))
                out["reappeared"]+=int(mode=="new" and seed in all_seen)
                for arm in arms:
                    indices=ranks[first,names.index(arm)]
                    found={row["order"][v] for v in indices}
                    assert len(found)==3 and found<=prior
                    out[arm]+=int(bool(truth&found))
                first+=1
                start+=len(arr)
            # Separate prefix estimator: expire old paths, remove deletions, add current change last.
            active={f:k for f,k in active.items() if k>index-512}
            for op,f in changes:
                if op=="D":
                    active.pop(f,None)
            if 0<len(touched)<=30:
                active.update(dict.fromkeys(touched,index))
            all_seen.update(touched)
        assert next(generated,None) is None
        results[repo]=dict(out)
        print(mode,repo,first,round(perf_counter()-t,1),flush=True)
    assert start==len(x) and first==len(sizes) and next(saved,None) is None
    summary=read(OUT/"results.json")["results"][mode]
    assert first==summary["n"] and len(results)==24
    assert sum(g["visible"] for g in results.values())==summary["eligible"]
    for project,row in results.items():
        ref=summary["projects"][project]
        assert ref["n"]==row["visible"] and all(ref["hits"][a]==row[a] for a in arms)
    scores={a:100*sum(g[a]/g["visible"] for g in results.values())/len(results) for a in arms}
    for a in scores:
        assert math.isclose(scores[a],summary["panels"]["eligible"]["metrics"]["hit3"]["scores"][a]["macro"],abs_tol=1e-9)
    result=dict(done=now(),seconds=perf_counter()-t,mode=mode,projects=results,n=first,macro=scores,candidate_rows=start,
                reappeared=sum(x["reappeared"] for x in results.values()),visible=summary["eligible"],
                checks="Raw prefix regeneration, numerical features and two complete rankers, independent step, seed, "
                       "prior-active-candidate and gold checks, per-project macro scores. Prior 512 changes, width <=30.",
                sources=files([Path(__file__),OUT/"results.json",OUT/"registered.json",OUT/"models.json"]),
                generated_input=0,generated_output=0,api_cny=0)
    receipt(WORK/("public-"+mode+".json"),result)
    print(scores,result["reappeared"])


if __name__=="__main__":
    assert __debug__ and sys.argv[1] in ("new","seen")
    verify_mode(sys.argv[1])
