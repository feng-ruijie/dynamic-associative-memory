"""Estimate the chance of a correct commitment from prior confirmed cue uses."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from math import log1p, isfinite
from pathlib import Path
import json
import numpy as np

from . import episode_change as ec, return_policy as rp
from .session_recall import DAY


def _match(e, cue):
    v,c = cue
    return bool(v or c) and (not v or v==e.get('view')) and (not c or c==e.get('context'))


def _votes(seq, key):
    yes = [r['task']==key for r in seq]
    n = len(yes)
    count = sum(yes)
    return (log1p(n),log1p(count),count/max(n,1),float(bool(yes and yes[-1])))


def _recent(seq,key):
    if not seq:
        return (0.,)*8
    most = [r['task']==key for r in reversed(seq)]
    run = next((i for i,m in enumerate(most) if not m),len(seq))
    gap = next((i for i,m in enumerate(most) if m),len(seq))
    days = len({r['time']//DAY for r in seq if r['task']==key})
    return (log1p(run),log1p(gap),log1p(days),
            *(sum(most[:k])/min(k,len(seq)) for k in (2,3,5)),
            *(sum(decay**i*y for i,y in enumerate(most))/sum(decay**i for i in range(len(seq)))
              for decay in (.5,.85)))


def _innovations(seq,query):
    """Other cues can reveal a recent disruption even when a local streak is short."""
    grouped = defaultdict(list)
    for e in seq:
        grouped[e.get('view'),e.get('context')].append(e['task'])
    def instability(relevant):
        changes = collisions = count = 0
        for k,ts in grouped.items():
            if not relevant(k) or len(ts)<3 or k==query:
                continue
            mode = Counter(ts[:-1]).most_common(1)[0][0]
            changes += (ts[-1]!=mode)
            collisions += (ts[-2]!=ts[-1])
            count += 1
        return changes/max(1,count),collisions/max(1,count)
    return (*instability(lambda k:True),*instability(lambda k:k[0]==query[0]),
            *instability(lambda k:k[1]==query[1]))


def design(tasks, history, view, context):
    """No ground-truth choice, scenario type, or future date enters this routine."""
    tasks = sorted(set(tasks))
    if len(tasks)<2:
        raise ValueError('Need competing memories')
    seq = []
    seen = set()
    for row in history:
        k = (row['time']//DAY,row.get('view'),row.get('context'),row['task'])
        if row['task'] in tasks and k not in seen:
            seq.append(row)
            seen.add(k)
    cue = view,context
    pair = [r for r in seq if _match(r,cue)]
    views = [r for r in seq if view and r.get('view')==view]
    streams = [r for r in seq if context and r.get('context')==context]
    arms = (seq,views,streams,pair)
    previous = ec.infer(tasks,history,*cue,noise=0.)
    current = ec.infer(tasks,history,*cue)
    extra = _innovations(seq,cue)
    values = []
    for t in tasks:
        features = [len(tasks), *[x for arm in arms for x in _votes(arm,t)]]
        features.extend(x for arm in arms for x in _recent(arm,t))
        features.extend(extra)
        for pred in (previous,current):
            features.extend([pred.masses.get(t,0.), *[pred.regimes.get(r,0.) for r in ('stable','change','transient')],
                             *[pred.projections.get(p,0.) for p in ('view','context','joint')]])
        values.append(features)
    return tasks,np.asarray(values,dtype='f4'),bool(views or streams)


@dataclass(frozen=True)
class Selection:
    task: str | None
    scores: dict
    confidence: float
    reason: str


def classify(x, sizes, model):
    cols = model['columns']
    values = x[:,cols].astype(float)
    return rp.tree_logits(rp.aggregate(values,sizes,'point'),model['tree'])


def select(tasks,history,view,context,model,*,wrong_cost=5.,ask_cost=1.):
    if not (isfinite(wrong_cost) and wrong_cost>0 and isfinite(ask_cost) and ask_cost>=0):
        raise ValueError('Invalid decision costs')
    roster,x,found = design(tasks,history,view,context)
    if not found:
        return Selection(None,{},0.,'unseen')
    raw = classify(x,np.array([len(roster)]),model)
    top = int(raw.argmax())
    calibrated = float(rp.sigmoid(model['slope']*raw[top]+model['bias']))
    candidate = roster[top] if (1.-calibrated)*wrong_cost<ask_cost and (raw==raw[top]).sum()==1 else None
    return Selection(candidate,dict(zip(roster,raw.tolist())),calibrated,
                     'accepted' if candidate else 'uncertain')
