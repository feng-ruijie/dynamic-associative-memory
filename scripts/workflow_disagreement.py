"""Retrospective diagnostic only. No new predictions or independent claims."""
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter
import json

from associative_memory import action_proposal
from .workflow_trial.freeze import ROOT,RUN,save,sha
from .workflow_trial.encode import read
from .workflow_trial.evaluate import DEST


def main():
    t=perf_counter()
    cases=read(RUN/'hold.inputs.json')
    sim=read(RUN/'hold.sim.json')
    params=read(RUN/'params.json')['params']
    predictions=[json.loads(s) for s in (RUN/'rankings.jsonl').read_bytes().splitlines()]
    outcomes={r['id']:r['actual'] for r in read(RUN/'hold.targets.json')}
    rows=[]
    for c,p in zip(cases,predictions,strict=True):
        k=c['id']
        v=action_proposal.suggest(c['history'],c['tools'],c['query'],sim[k],params)
        assert c['id']==p['id']
        assert v.candidates==tuple(dict.fromkeys([p['top']['content'],p['top']['dynamic']]))
        ranking=p['scores']['content']
        gap=ranking[0][1]-ranking[1][1]
        rows.append(dict(id=k,action=v.action,candidates=list(v.candidates),gap=gap,
                         correct_static=p['top']['content']==outcomes[k],correct_dynamic=p['top']['dynamic']==outcomes[k]))
    grouped={}
    ns=sum(r['action']=='suggest' for r in rows)
    for name,subset in [('agree',[r for r in rows if r['action']=='suggest']),
                        ('disagree',[r for r in rows if r['action']=='clarify']),
                        ('same_coverage_static_margin',sorted(rows,key=lambda r:-r['gap'])[:ns])]:
        grouped[name]=dict(n=len(subset),static=sum(r['correct_static'] for r in subset),
                           dynamic=sum(r['correct_dynamic'] for r in subset),
                           neither=sum(not r['correct_static'] and not r['correct_dynamic'] for r in subset))
    out=ROOT/'runs/workflow-disagreement-20261214'
    out.mkdir(exist_ok=True)
    save(out/'decisions.json',rows)
    summary=dict(status='Post hoc. The two proposed choices can both be incorrect. Never execute from agreement alone.',
            recorded=datetime.now().astimezone().isoformat(),seconds=perf_counter()-t,groups=grouped,
            initial=sha(DEST),code=sha(Path(action_proposal.__file__)),calls=0,api_cny=0,
            input_tokens=0,output_tokens=0,embeddings='reused from parent run',
            artifacts={(out/'decisions.json').relative_to(ROOT).as_posix():sha(out/'decisions.json')})
    dest=DEST.with_name('workflow-disagreement-20261214.json')
    if dest.exists():
        for k in ('seconds','recorded'):
            summary[k]=read(dest)[k]
    save(dest,summary)
    print(grouped,sha(dest))


if __name__=='__main__':
    main()
