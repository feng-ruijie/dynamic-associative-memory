"""Separate a persistent change of habit from a temporarily uninformative suffix."""
from collections import defaultdict
from dataclasses import dataclass
from math import exp,log,isfinite

from .context_binding import _segments,_pairs
from .session_recall import DAY


@dataclass(frozen=True)
class ChangeEvidence:
    task: str | None
    masses: dict[str,float]
    projections: dict[str,float]
    regimes: dict[str,float]
    support: tuple[str,...]


def _components(events, target, classes, prior, drift, noise):
    """Explicit categorical evidence over stable, changed and transient tails."""
    keys = [(key,t) for _,key,t in events]
    prefix = list(_segments(keys,target,classes,prior))
    suffix = list(_segments(reversed(keys),target,classes,prior))
    full = prefix[-1][0]
    cuts = [j for j in range(1,len(events)) if events[j-1][0]!=events[j][0]]
    yield 'stable',log(1.-drift-noise) if cuts else 0., prefix[-1][1]
    for j in cuts:
        mass,previous = prefix[j]
        recent,latest = suffix[-1-j]
        base = mass-full-log(len(cuts))
        if drift:
            yield 'change',log(drift)+base+recent, latest
        if noise:
            # A burst can refute the earlier forecast without establishing a
            # coherent new mapping. In this branch the original habit persists.
            yield 'transient',log(noise)+base-(len(events)-j)*log(classes), previous


def infer(tasks, history, view, context, *, prior=.5, drift=.01, noise=.01, threshold=.55):
    if not (0<=drift and 0<=noise and drift+noise<1 and isfinite(prior) and prior>0 and 0<threshold<=1):
        raise ValueError('Invalid routine priors')
    tasks = sorted(set(tasks))
    n = len(tasks)
    if n<2:
        raise ValueError('Need competing candidates')
    index = {t:i for i,t in enumerate(tasks)}
    seen,ids = set(),set()
    rows = []
    prev = -1
    for row in history:
        if row['time']<prev or row['id'] in ids:
            raise ValueError('Out-of-order or repeated observation')
        prev = row['time']
        ids.add(row['id'])
        if row['task'] not in index:
            continue
        item = (row['time']//DAY,row.get('view'),row.get('context'),index[row['task']])
        if item not in seen:
            rows.append((*item,row['id']))
            seen.add(item)
    pool = []
    support = set()
    for projection in ('overall','view','context','joint'):
        target = _pairs(projection,view,context)
        if not target:
            continue
        sequence = [(d,_pairs(projection,v,c),t) for d,v,c,t,k in rows]
        if projection!='overall':
            match = {k for (_,v,c,_,k) in rows if _pairs(projection,v,c)==target}
            if not match:
                continue
            support.update(match)
        ll = list(_segments([(key,t) for _,key,t in sequence],target,n,prior))[-1][0]
        branches = [sequence]
        if projection=='joint':
            branches = [[s for s in sequence if s[1] and s[1][j]==target[j]] for j in (0,1)]
        for branch in branches:
            for regime,z,counts in _components(branch,target,n,prior,drift,noise):
                pool.append((projection,regime,ll+z-log(len(branches)),counts))
    if not support:
        return ChangeEvidence(None,{},{},{},())
    highest = max(r[2] for r in pool)
    denominator = sum(exp(r[2]-highest) for r in pool)
    masses = dict.fromkeys(tasks,0.)
    projections = defaultdict(float)
    regimes = defaultdict(float)
    for p,kind,ll,counts in pool:
        w = exp(ll-highest)/denominator
        projections[p] += w
        regimes[kind] += w
        total = sum(counts)+prior*n
        for key,count in zip(tasks,counts,strict=True):
            masses[key] += w*(count+prior)/total
    first,second = sorted(tasks,key=masses.get,reverse=True)[:2]
    accept = masses[first]>=threshold and masses[first]-masses[second]>1.e-10
    return ChangeEvidence(first if accept else None,masses,dict(projections),dict(regimes),
                          tuple(r[-1] for r in rows if r[-1] in support))
