"""Sparse, per-dialogue usage feedback from model-cited evidence.

History is collected by a fixed logging policy. No answers, gold labels or model
scores are used in the weighting rule. Keep direct query-to-citation retrieval
separate from propagation through co-cited pairs so each can be ablated.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np


@dataclass(frozen=True)
class CitationEvent:
    namespace: str
    event_id: str
    query: str
    shown: tuple[str, ...]
    cited: tuple[str, ...]

    def __post_init__(self):
        if not self.event_id or not self.namespace or not self.query.strip():
            raise ValueError('Missing feedback identity')
        if len(set(self.shown)) != len(self.shown) or len(set(self.cited)) != len(self.cited):
            raise ValueError('Duplicate IDs')
        if not set(self.cited) <= set(self.shown):
            raise ValueError('Citation outside the supplied evidence')


def validate_history(events):
    if len({e.namespace for e in events}) > 1:
        raise ValueError('Mixed namespaces')
    if len({e.event_id for e in events}) != len(events):
        raise ValueError('Duplicate feedback events')


def usage_edges(events, cfg, field='cited'):
    """Same undirected additive update and lazy decay as Store, on an isolated trace."""
    validate_history(events)
    if field not in ('shown','cited','rank_matched'):
        raise ValueError(field)
    state = {}
    for step, e in enumerate(events, 1):
        ids = e.shown[:len(e.cited)] if field == 'rank_matched' else getattr(e, field)
        for pair in combinations(sorted(ids),2):
            weight, prior, n = state.get(pair,(0.,step,0))
            w = min(cfg.max_weight,weight * cfg.retention ** (step-prior) + cfg.learning_rate)
            state[pair] = w,step,n+1
    return [dict(node_lo=a,node_hi=b,weight=w*cfg.retention**(len(events)-last),
                 coactivation_count=n,last_activated_step=last)
            for (a,b),(w,last,n) in sorted(state.items())]


class CitationHistory:
    """Read-only retrieval from past interactions. Each event is an immutable set of cited IDs."""
    def __init__(self, events, encoder, retention=.98):
        self.events = tuple(events)
        validate_history(self.events)
        self.encoder = encoder
        if not 0 < retention <= 1:
            raise ValueError('Invalid retention')
        self.retention = retention
        self.popularity = Counter(n for e in self.events for n in e.cited)
        if self.events:
            self.matrix = np.stack([encoder.encode(e.query) for e in self.events])
            if not np.isfinite(self.matrix).all():
                raise ValueError('Non-finite query')

    def activate(self, namespace, query, seed_scores):
        """Return both channels independently. A singleton can never create a pair."""
        if not self.events:
            return {},{},[]
        if namespace != self.events[0].namespace:
            raise ValueError('Cannot retrieve another dialogue')
        sim = self.matrix @ self.encoder.encode(query)
        if not np.isfinite(sim).all():
            raise ValueError('Non-finite query similarity')
        # Center within this dialogue: common names and the embedding instruction
        # can give a high cosine to nearly every question about the same person.
        center = float(np.median(sim))
        scale = max(.025,float(np.std(sim)))
        direct = defaultdict(float)
        pair = defaultdict(float)
        log = []
        for rank,i in enumerate(sorted(range(len(sim)),key=lambda i:(-sim[i],i)),1):
            e = self.events[i]
            z = (float(sim[i])-center)/scale
            if not e.cited or z<=0 or sim[i]<=0:
                continue
            decay = self.retention**(len(sim)-1-i)
            strength = min(1.,z/2) * decay / math.sqrt(len(e.cited))
            for mid in e.cited:
                # The other endpoint, never the proposed document itself, must
                # have an independent direct match on the new question.
                anchor=max((seed_scores.get(a,0.) for a in e.cited if a!=mid),default=0.)
                base=strength/math.sqrt(self.popularity[mid])
                d=base if rank<=3 and z>=1 else 0.
                p=base*anchor
                if d:
                    direct[mid]=max(direct[mid],d)
                if p:
                    pair[mid]=max(pair[mid],p)
                if d or p:
                    log.append(dict(target=mid,event_id=e.event_id,rank=rank,cosine=float(sim[i]),
                                    z=z,direct=d,paired=p))
        return dict(direct),dict(pair),log


def rerank(ranked, expanded_scores, already_shown, direct, paired, gain, max_additions=2):
    """Offer limited replacements. The caller still packs whole records under the same budget."""
    if gain<0 or max_additions<0:
        raise ValueError('Negative reinforcement')
    scores={r['memory_id']:r['score'] for r in ranked}
    if not gain or not max_additions:
        return scores,{}
    proposed={}
    for mid in (direct.keys() | paired.keys()) - set(already_shown):
        if mid not in expanded_scores:
            raise ValueError('Unknown target ID')
        base=float(expanded_scores[mid])
        bonus=gain*(direct.get(mid,0.)+paired.get(mid,0.))
        if bonus>0 and base>0:
            proposed[mid]=max(scores.get(mid,0.),base+bonus)
    accepted=sorted(proposed,key=lambda n:(-proposed[n],n))[:max_additions]
    chosen={mid:proposed[mid] for mid in accepted}
    scores.update(chosen)
    return scores,chosen
