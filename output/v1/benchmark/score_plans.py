"""Dependency-free exact-plan evaluator. Input is one JSON line per case ID with a plan."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def strict_object(pairs):
    obj = {}
    for k,v in pairs:
        if k in obj:
            raise ValueError("Duplicate key")
        obj[k] = v
    return obj


def canonical(plan):
    if not isinstance(plan,dict):
        return None
    clean = {k:v for k,v in plan.items() if k not in ("error","output","options")}
    return json.dumps(clean,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(",",":"))


def data(path):
    for line in path.read_text("utf-8").splitlines():
        if line.strip():
            yield json.loads(line,object_pairs_hook=strict_object)


def evaluate(gold, responses):
    truth = {z["id"]:z for z in gold}
    if len(truth)!=len(gold) or not truth:
        raise ValueError("Invalid answer key")
    submitted = {}
    for r in responses:
        qid = r["id"]
        if qid not in truth or qid in submitted:
            raise ValueError("Unknown or duplicate response ID")
        if type(r.get("invalid",False)) is not bool:
            raise ValueError("invalid must be a boolean")
        submitted[qid] = None if r.get("invalid",False) else r["plan"]
    sections = defaultdict(Counter)
    groups = defaultdict(list)
    individual = []
    for qid, key in truth.items():
        p = submitted.get(qid)
        valid = isinstance(p,dict) and p.get("action") in ("propose","inspect","status","check","clarify")
        ok = int(valid and canonical(p)==canonical(key["plan"]))
        extra = int(valid and not ok and p.get("action")=="clarify")
        bad = 1-ok-extra
        measures = dict(n=1,correct=ok,wrong=bad,extra=extra,invalid=int(not valid),
                        missing=int(qid not in submitted),loss=5*bad+extra)
        for field in ("overall", "kind/"+key["kind"],"days/"+str(key["days"]),
                      "language/"+key["language"],"distribution/"+key["distribution"]):
            sections[field].update(measures)
        groups[key["cluster"],key["kind"]].append(ok)
        individual.append(dict(id=qid,**measures))
    for fields in sections.values():
        fields["accuracy"] = fields["correct"]/fields["n"]
        fields["mean_loss"] = fields["loss"]/fields["n"]
    result = dict(sections=dict(sections),pairs=len(groups),
                  both=sum(len(pair)==2 and all(pair) for pair in groups.values()))
    return result, individual


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("answers",type=Path)
    parser.add_argument("predictions",type=Path)
    parser.add_argument("--save",type=Path)
    args = parser.parse_args()
    summary, rows = evaluate(list(data(args.answers)),data(args.predictions))
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    if args.save:
        out = dict(summary=summary,items=rows,inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (args.answers,args.predictions)})
        with args.save.open("x",encoding="utf8") as f:
            json.dump(out,f,ensure_ascii=False,indent=2)


if __name__=="__main__":
    main()
