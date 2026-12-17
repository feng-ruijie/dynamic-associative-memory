"""Learned usage activation from a query's similarity to earlier retrieval events."""
from collections import defaultdict
from math import expm1, isfinite, sqrt
import numpy as np


class SemanticReplay:
    """Recall latent pairs without requiring an exact hit on either endpoint.

    Each event contributes once per target. The routing gate first compares
    the probe to the dialogue's own similarity background. The best *other*
    endpoint supplies a bounded corroboration boost, not a hard prerequisite.
    """
    def __init__(self, events, *, retention=.998):
        self.events=tuple(events)
        if not 0<retention<=1 or len({e.event_id for e in self.events})!=len(self.events):
            raise ValueError('Invalid retention or repeated event identity')
        self.retention=retention
        self.vectors=None

    def similarities(self, query, encoder):
        if not self.events:
            return []
        if self.vectors is None:
            # A question is encoded as a query, not as a memory document.
            x=np.stack([encoder.encode(e.query) for e in self.events])
            if not np.isfinite(x).all():
                raise ValueError('Non-finite history vectors')
            self.vectors=x/np.maximum(1.e-12,np.linalg.norm(x,axis=1,keepdims=True))
        q=np.asarray(encoder.encode(query),dtype=float)
        return self.vectors @ (q/max(float(np.linalg.norm(q)),1.e-12))

    def activate(self, similarity, relevance, seeds, *, limit=5, degree=5,
                 allow_unseeded=True, min_similarity=.67):
        sim=np.asarray(similarity,dtype=float)
        if sim.shape!=(len(self.events),) or not np.isfinite(sim).all():
            raise ValueError('Expected a finite similarity for each event')
        if not self.events or limit<=0 or degree<=0:
            return {}
        # For short histories the empirical median is too unstable to gate.
        floor=min_similarity
        if len(sim)>=10:
            floor=max(floor,min(.82,float(np.median(sim)+np.std(sim))))
        groups={}
        contributions=defaultdict(list)
        for i in np.argsort(-sim,kind='stable'):
            if sim[i]<=floor:
                break
            e=self.events[i]
            key=e.query.casefold().strip()
            if len(groups)>=limit and key not in groups:
                continue
            members=[m for m in e.shown if m in relevance]
            if len(members)<2:
                continue
            groups[key]=1
            confidence=(min(1.,float(sim[i]))-floor)/(1.-floor)
            strength=confidence**2 * self.retention**(len(sim)-1-int(i))
            ordered=sorted(members,key=lambda m:(m not in seeds,-relevance[m],m))
            for k,target in enumerate(e.shown):
                if target not in relevance:
                    continue
                peer=ordered[1] if target==ordered[0] else ordered[0]
                seeded=peer in seeds
                if not allow_unseeded and not seeded:
                    continue
                credit=1. if e.credits is None else e.credits[k]
                if credit<=0:
                    continue
                corroboration=.55+.45*min(1.,sqrt(max(0.,relevance[peer])))
                contributions[target].append((strength*credit*corroboration,peer,seeded,e.event_id))
        paths={}
        for target,values in contributions.items():
            top=max(values,key=lambda e:e[0])
            mass=sum(v[0] for v in values)
            score=-expm1(-mass)
            paths[target]=dict(kind='usage',activation='seed' if top[2] else 'history',
                  seed_id=top[1],seed_score=float(relevance[top[1]]),effective_weight=float(mass),
                  contribution=float(score),edge_score=float(score),events=[v[3] for v in values])
        best=sorted(paths,key=lambda m:(-paths[m]['contribution'],-relevance[m],m))
        return {m:paths[m] for m in best[:limit*degree]}


def rescore(base,paths,*,k,slots,gain,protect=1):
    """Allocate at most 'slots' challengers using a gap scaled to current scores."""
    if not base or not paths or gain<=0 or slots<=0 or k<=0:
        return {}
    if not isfinite(gain):
        raise ValueError('Invalid gain')
    order=sorted(base,key=lambda m:(-base[m],m))
    leaders=set(order[:k])
    if not leaders:
        return {}
    floor=base[order[min(k,len(order))-1]]
    peak=base[order[0]]
    if peak<=0 or floor<0:
        return {}
    extra={}
    challengers={}
    for m,path in paths.items():
        if m not in base:
            continue
        strength=path['contribution']
        if not 0<strength<=1:
            continue
        bonus=gain*strength*peak
        if m in leaders:
            extra[m]=bonus
        else:
            # A confident cue covers part of the actual shortfall to the
            # decision boundary. Weak associations still need direct evidence.
            gap=max(0.,floor-base[m])
            bonus+=gap*strength
            challengers[m]=bonus
    best=sorted(challengers,key=lambda m:(-base[m]-challengers[m],m))
    for m in best[:min(slots,max(0,k-protect))]:
        extra[m]=challengers[m]
    return extra
