"""Query-dependent propagation through jointly used memories, independent of storage."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import expm1, isfinite, log1p, sqrt
import re
import unicodedata


def features(text: str) -> frozenset[str]:
    terms = re.findall(r"[^\W_]+", unicodedata.normalize('NFKC', text).casefold())
    tokens = []
    for term in terms:
        tokens.extend(re.findall(r"[\u3400-\u9fff]|[^\u3400-\u9fff]+", term))
    return frozenset(tokens + [a + ' ' + b for a, b in zip(tokens, tokens[1:])])


@dataclass(frozen=True)
class Selection:
    event_id: str
    query: str
    shown: tuple[str, ...]
    # Optional strengths derived from earlier feedback, in display order.
    credits: tuple[float, ...] | None = None

    def __post_init__(self):
        if not self.event_id or len(set(self.shown)) != len(self.shown):
            raise ValueError('Need a unique event and distinct memory IDs')
        if self.credits is not None and (len(self.credits) != len(self.shown) or
                any(not isfinite(v) or not 0 <= v <= 1 for v in self.credits)):
            raise ValueError('Expected one credit in [0,1] per displayed memory')


class ContextualUsage:
    """Immutable snapshot. A current seed can only vote for a different endpoint.

    Index by seed rather than scanning all historical pairs on every lookup.
    Question affinity gates the past event, then evidence from distinct seeds
    combines before saturation. A single display cannot create a self-loop.
    """
    def __init__(self, events, *, retention=0.98):
        if not 0 < retention <= 1:
            raise ValueError('Invalid retention')
        self.events = tuple(events)
        if len({e.event_id for e in self.events}) != len(self.events):
            raise ValueError('Repeated feedback ID')
        self.retention = retention
        self.index = defaultdict(list)
        self.postings = defaultdict(list)
        self.terms = [features(e.query) for e in self.events]
        counts = Counter(t for group in self.terms for t in group)
        self.idf = {term:log1p((len(self.events)+1)/(freq+1)) for term,freq in counts.items()}
        self.mass = [sum(self.idf[t] for t in sorted(group)) for group in self.terms]
        for i,e in enumerate(self.events):
            for m in e.shown:
                self.index[m].append(i)
            for term in self.terms[i]:
                self.postings[term].append(i)

    def recall_pairs(self, query, seeds, relevance, cap, query_k, *,
                     learning_rate=.1, max_weight=1., minimum=.35):
        """Activate co-used pairs from matching requests even if both endpoints missed.

        Search historical prompts using an inverted index. Cap distinct matching
        prompts, not events: repeated interactions still contribute with decay.
        Never count a pair already traversable from a direct seed a second time.
        """
        if cap <= 0 or query_k <= 0 or not self.events:
            return {}
        overlap = Counter()
        mass = 0.
        for term in sorted(features(query)):
            mass += self.idf.get(term, log1p(len(self.events)+1))
            for i in self.postings.get(term, ()):
                overlap[i] += self.idf[term]
        matched = {}
        for i, shared in overlap.items():
            similarity = min(1., shared / sqrt(mass*self.mass[i]))
            if similarity >= minimum:
                matched[i] = similarity
        prompts = set()
        groups = defaultdict(list)
        for i in sorted(matched, key=lambda j:(-matched[j],-j)):
            signature = self.terms[i]
            if signature not in prompts and len(prompts) >= query_k:
                continue
            e = self.events[i]
            missing = [m for m in e.shown if m in relevance and m not in seeds]
            if len(missing) < 2:
                continue
            prompts.add(signature)
            # One vote per event and target, even in a large slate.
            peers = sorted(missing, key=lambda m:(-relevance[m],m))
            credit = dict(zip(e.shown,e.credits)) if e.credits is not None else {}
            for target in missing:
                source = peers[1] if target==peers[0] else peers[0]
                weight = learning_rate * self.retention**(len(self.events)-i-1) * credit.get(target,1.)
                if weight>0:
                    groups[source,target].append((i,weight))
        edges = defaultdict(list)
        for (source,target), events in groups.items():
            strength = sum(w for _,w in events)
            affinity = sum(w*matched[i]**2 for i,w in events)/strength
            normalized = min(1.,strength/max_weight)
            edges[target].append(dict(kind='usage', activation='history', seed_id=source,
                seed_score=affinity, contribution=affinity*normalized,
                edge_score=normalized, effective_weight=strength,
                events=[self.events[i].event_id for i,_ in events]))
        best = sorted(edges, key=lambda m:(-max(p['contribution'] for p in edges[m]),-relevance[m],m))
        return {m:edges[m] for m in best[:cap*query_k]}

    def paths(self, query, seeds, available, cap, *, learning_rate=.1, max_weight=1.):
        """Return rank contributions and provenance under a per-seed fanout."""
        if cap <= 0 or not self.events or not seeds:
            return {}
        question = features(query)
        if not question:
            return {}
        unseen = log1p(len(self.events)+1)
        mass = sum(self.idf.get(t, unseen) for t in sorted(question))
        matched = {}
        paths = defaultdict(list)
        for seed, relevance in seeds.items():
            if seed not in available or relevance <= 0:
                continue
            weights = Counter()
            sources = defaultdict(list)
            for i in self.index.get(seed, ()):
                event = self.events[i]
                if i not in matched:
                    shared = sum(self.idf[t] for t in sorted(question & self.terms[i]))
                    sim = shared / sqrt(mass*self.mass[i]) if self.mass[i] else 0.
                    # Suppress overlap explained by broad topic words or a shared name.
                    matched[i] = max(0., (sim-.15)/.85)**2
                if not matched[i]:
                    continue
                age = len(self.events)-1-i
                strength = (learning_rate / max_weight) * self.retention**age * matched[i]
                for k, target in enumerate(event.shown):
                    if target == seed or target not in available:
                        continue
                    credit = 1. if event.credits is None else event.credits[k]
                    if credit <= 0:
                        continue
                    weights[target] += strength * credit
                    sources[target].append(event.event_id)
            for target in sorted(weights, key=lambda m:(-weights[m], m))[:cap]:
                # Convert the raw additive weight to bounded evidence on a
                # single-event scale rather than dividing every edge by a full cap.
                value = -expm1(-10 * weights[target])
                paths[target].append(dict(kind='usage', seed_id=seed, seed_score=relevance,
                                          edge_score=value, contribution=value*relevance,
                                          effective_weight=weights[target], events=sources[target]))
        return dict(paths)


def combine(paths):
    """Bounded union of the support provided by distinct seed nodes."""
    remaining = 1.
    for path in paths:
        if path['kind'] == 'usage':
            remaining *= 1. - min(1., max(0., path['contribution']))
    return 1. - remaining


def promote(base, support, *, k, slots, beta, learning_rate):
    """Use evidence strength relative to one update and the current top-k boundary.

    Baseline additive scores remain the floor. Only a bounded number of
    challengers can receive the extra margin. A score below zero, an absent
    graph, or zero usage gain can never force a replacement.
    """
    if not slots or not beta or not support or not base or k < 1:
        return {}
    eligible = sorted(base,key=lambda m:(-base[m],m))
    if len(eligible)<=k:
        return {}
    leaders = set(eligible[:k])
    cutoff = base[eligible[k-1]]
    if cutoff<=0:
        return {}
    extra = {}
    for m,value in support.items():
        if m in leaders or value<=0 or base.get(m,0.)<=0:
            continue
        ordinary = base[m]+beta*value
        if ordinary>cutoff:
            continue
        confidence = -expm1(-value/learning_rate)
        # Pay the actual gap only if support clears a relevance-dependent
        # threshold. Very weak semantic matches still cannot jump the queue.
        gap = cutoff-ordinary
        margin = beta*confidence*cutoff
        if gap > 2*margin:
            continue
        extra[m] = gap + (margin - gap/2)
    accepted = sorted(extra,key=lambda m:(-(base[m]+beta*support[m]+extra[m]),m))[:slots]
    return {m:extra[m] for m in accepted}
