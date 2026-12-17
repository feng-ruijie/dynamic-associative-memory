"""Recover a typed chain of previously co-used items from one visible starting cue."""
from dataclasses import dataclass
from collections import Counter
from math import isfinite

from . import episode_change


@dataclass(frozen=True)
class Use:
    receipt: str
    tick: int
    source: str
    destination: str


@dataclass(frozen=True)
class Path:
    items: tuple
    weight: float
    support: tuple
    runner_up: float
    missing: str | None

    def accepted(self, minimum):
        if not isfinite(minimum) or not 0<=minimum<=1:
            raise ValueError('Invalid commitment threshold')
        return self.missing is None and self.weight>=minimum and self.weight>self.runner_up+1.e-10


def _links(source, targets, layer, rule):
    hits = [row for row in layer if row.source==source]
    if not hits:
        return {}
    counts = Counter(row.destination for row in hits)
    if rule=='binary':
        scores = {k:1./len(counts) for k in counts}
    elif rule=='last':
        scores = {hits[-1].destination:1.}
    elif rule=='count':
        scores = {k:n/len(hits) for k,n in counts.items()}
    elif rule=='decay':
        mass = Counter()
        for i,row in enumerate(reversed(hits)):
            mass[row.destination] += .8**i
        scores = {k:n/sum(mass.values()) for k,n in mass.items()}
    elif rule=='adaptive':
        if len(targets)==1:
            scores = {targets[0]:1.}
        else:
            past = [dict(time=r.tick,id=r.receipt,task=r.destination,view=r.source,context=None)
                    for r in layer]
            posterior = episode_change.infer(targets,past,source,None)
            # Do not introduce a path without at least one observed edge.
            scores = {k:posterior.masses[k] for k in counts}
    else:
        raise ValueError('Unsupported path policy')
    return {k:(p,tuple(row.receipt for row in hits if row.destination==k)) for k,p in scores.items()}


def retrieve(seed, layers, events, *, before, rule='adaptive'):
    """Decode the highest joint-weight paths over a typed acyclic role sequence.

    Each node has at most two survivor paths. Keeping two rather than one
    allows an exact margin for the entire recovered sequence. Only prior
    accepted uses are supplied. Superseded memory IDs are excluded by catalog.
    """
    if not seed or not layers or type(before) is not int:
        raise ValueError('Expected a visible cue, role order and timestamp')
    owner = {seed:-1}
    for j,(name,targets) in enumerate(layers.items()):
        for item in targets:
            if item in owner:
                raise ValueError('References must belong to exactly one role')
            owner[item] = j
    observed = [[] for _ in layers]
    seen = set()
    last = -1
    for row in events:
        if row.tick>=before:
            continue
        if row.tick<last or not row.receipt or row.receipt in seen:
            raise ValueError('Invalid co-use timeline')
        last = row.tick
        seen.add(row.receipt)
        target = owner.get(row.destination)
        if target is None or target<0:
            continue
        if target==0 and owner.get(row.source,-1)!=-1:
            continue
        if target>0 and owner.get(row.source)!=target-1:
            continue
        observed[target].append(row)
    active = {seed:[(1.,(),())]}
    for index,(role,targets) in enumerate(layers.items()):
        candidates = {}
        for source,paths in active.items():
            edges = _links(source,sorted(targets),observed[index],rule)
            for item,(w,evidence) in edges.items():
                for weight,trail,previous in paths:
                    candidates.setdefault(item,[]).append((weight*w,trail+(item,),previous+(evidence,)))
        if not candidates:
            return Path((),0.,(),0.,role)
        active = {item:sorted(rows,key=lambda r:(-r[0],r[1]))[:2] for item,rows in candidates.items()}
    ranked = sorted((r for rows in active.values() for r in rows),key=lambda r:(-r[0],r[1]))
    best,trail,cues = ranked[0]
    return Path(trail,best,cues,ranked[1][0] if len(ranked)>1 else 0.,None)
