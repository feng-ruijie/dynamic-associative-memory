"""Scoring shared between local policies and external memory adapters."""
from __future__ import annotations

from collections import Counter,defaultdict
from statistics import fmean
import numpy as np
from .common import read,RUN,sha
from associative_memory.v1.engine import normalized_plan


def records(stage):
    d=RUN/stage
    spec=read(d/'dataset.json')
    assert sha(d/'prefixes.json')==spec['inputs'] and sha(d/'answers.json')==spec['labels']
    return read(d/'prefixes.json'),read(d/'answers.json')


def strict(left,right):
    if type(left)!=type(right):
        return False
    if isinstance(left,dict):
        return set(left)==set(right) and all(strict(left[k],right[k]) for k in left)
    if isinstance(left,list):
        return len(left)==len(right) and all(strict(i,j) for i,j in zip(left,right))
    return left==right


def grade(proposal,label,*,invalid=False,memory_choice=None):
    if invalid or proposal is None:
        return dict(correct=0,wrong=1,extra=0,invalid=1,target=0,roles=0,all_roles=0,
                    cost=5,answer=0,exact_memory=0)
    predicted=normalized_plan(proposal.plan)
    task=proposal.task
    valid=label['target']
    hit=strict(predicted,label['plan'])
    ask=proposal.action=='clarify'
    extra=int(ask and not hit)
    bad=int(not hit and not ask)
    roles=label['materials']
    picked=proposal.materials
    matched=sum(1 for k,v in roles.items() if picked.get(k)==v)
    if memory_choice is None:
        memory_hit=int(task==valid and (not roles or matched==len(roles)))
    else:
        memory_hit=int(memory_choice['task']==valid and (not roles or strict(memory_choice.get('materials'),roles)))
    return dict(correct=int(hit),wrong=bad,extra=extra,invalid=0,target=int(bool(valid and task==valid)),
                roles=matched,all_roles=int(bool(roles) and matched==len(roles)),cost=5*bad+extra,
                answer=int(not ask),exact_memory=memory_hit)


def summarize(rows,methods):
    parts={'all':rows,'resolvable':[r for r in rows if r['kind']!='uncertain']}
    for field in ('kind','days','language','intent'):
        for value in sorted({r[field] for r in rows}):
            parts[f'{field}/{value}']=[r for r in rows if r[field]==value]
    result={}
    for name,subset in parts.items():
        data={}
        for method in methods:
            c=Counter()
            pairs=defaultdict(list)
            for row in subset:
                z=row['scores'][method]
                c.update(z)
                pairs[row['cluster'],row['kind']].append(z['correct'])
            total=len(subset)
            assert c['correct']+c['wrong']+c['extra']==total
            data[method]={**c,'accuracy':c['correct']/total,'mean_cost':c['cost']/total,
                          'both':sum(len(v)==2 and all(v) for v in pairs.values()),
                          'pairs':sum(len(v)==2 for v in pairs.values())}
        result[name]=dict(n=len(subset),methods=data)
    return result


def paired(rows,left,right,metric='correct',cluster='cluster'):
    signals=defaultdict(list)
    for r in rows:
        signals[r[cluster]].append(r['scores'][left][metric]-r['scores'][right][metric])
    values=np.asarray([sum(signals[k]) for k in sorted(signals)],dtype=float)
    counts=np.asarray([len(signals[k]) for k in sorted(signals)],dtype=float)
    idx=np.random.default_rng(20261216).integers(0,len(values),(10000,len(values)))
    scale=1 if metric=='cost' else 100
    bootstrap=scale*values[idx].sum(axis=1)/counts[idx].sum(axis=1)
    return dict(mean=float(scale*values.sum()/counts.sum()),
          bounds95=np.percentile(bootstrap,[2.5,97.5]).tolist(),
          bounds975=np.percentile(bootstrap,[1.25,98.75]).tolist(),
          clusters=len(values),wins=sum(int(x>0) for v in signals.values() for x in v),
          losses=sum(int(x<0) for v in signals.values() for x in v))
