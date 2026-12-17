"""Retrieve archived messages and grounded fact excerpts in the same budget."""
from bisect import bisect_right
from dataclasses import dataclass
from itertools import islice

from .fact_extraction import normalize_attribute
from .live_memory import render_turn


# Cormack, Clarke and Buettcher (SIGIR 2009).
RANK_OFFSET = 60


def source_ranks(items, limit):
    ranks = {}
    for score,_,source,_ in sorted(items,key=lambda item:(-item[0],-item[1])):
        if score<=0:
            break
        ranks.setdefault(source,len(ranks)+1)
        if len(ranks)==limit:
            break
    return ranks


@dataclass(frozen=True)
class Fact:
    source: str
    key: str
    attribute: str
    quote: str
    value: str
    available_at: int


class FactIndex:
    def __init__(self, turns, facts_by_source, encoder):
        self.encoder = encoder
        self.turns = tuple(turns)
        self.by_id = {row['turn_id']:row for row in self.turns}
        self.sequence = tuple(row['seq'] for row in self.turns)
        if len(self.by_id)!=len(self.turns) or any(a>=b for a,b in zip(self.sequence,self.sequence[1:])):
            raise ValueError('Fact sources must be unique and in chronological order')
        if not facts_by_source.keys() <= self.by_id.keys():
            raise ValueError('A fact has an unknown source')
        self.facts = tuple(sorted((self._grounded_fact(row,claim) for row in self.turns
                                   for claim in facts_by_source.get(row['turn_id'],())),
                                  key=lambda fact:fact.available_at))
        self.fact_sequence = tuple(fact.available_at for fact in self.facts)
        self.raw_vectors = encoder.encode_many([row['topic']+'\n'+row['content'] for row in self.turns]) if self.turns else None
        if self.facts:
            self.attribute_vectors = encoder.encode_many([fact.attribute for fact in self.facts])
            self.quote_vectors = encoder.encode_many([fact.quote for fact in self.facts])

    def _grounded_fact(self, row, claim):
        fields = {'available_at':row['seq'],**claim}
        fact = Fact(source=row['turn_id'],**fields)
        if type(fact.available_at) is not int or not row['seq']<=fact.available_at<=self.sequence[-1]:
            raise ValueError('A fact cannot be available before its source or outside the archive')
        if not fact.key or fact.key!=normalize_attribute(fact.attribute) or not fact.value or (
                fact.value not in fact.quote or fact.quote not in row['content']):
            raise ValueError('A fact does not have a verifiable source excerpt')
        return fact

    def _heads(self, visible):
        heads, previous = {}, {}
        for fact in sorted(visible,key=lambda item:self.by_id[item.source]['seq'],reverse=True):
            head = heads.setdefault(fact.key,fact)
            if normalize_attribute(fact.value)!=normalize_attribute(head.value):
                previous.setdefault(fact.key,fact)
        return heads,previous

    def _rankings(self, query, available, visible):
        raw_scores = self.raw_vectors[:available] @ query
        raw = [(score,row['seq'],row['turn_id'],None)
               for score,row in zip(raw_scores,self.turns[:available],strict=True)]
        if not visible:
            return raw,[]
        by_attribute = self.attribute_vectors[:len(visible)] @ query
        by_quote = self.quote_vectors[:len(visible)] @ query
        facts = [(max(a,q),self.by_id[fact.source]['seq'],fact.source,fact)
                 for a,q,fact in zip(by_attribute,by_quote,visible,strict=True)]
        return raw,facts

    def recall(self, question, *, boundary, policy, candidate_limit, context_fits, attribute_query=None):
        if policy not in ('history','atom','linked_atom','atom_full','fusion'):
            raise ValueError('Unknown fact retrieval policy')
        if type(boundary) is not int or boundary<0 or type(candidate_limit) is not int or candidate_limit<1:
            raise ValueError('Expected a visible boundary and positive candidate limit')
        if attribute_query is not None and policy!='fusion':
            raise ValueError('An attribute query requires fused retrieval')
        available = bisect_right(self.sequence,boundary)
        if not available:
            return dict(context='',sources=[])
        visible = ()
        if policy!='history' and self.facts:
            fact_count = bisect_right(self.fact_sequence,boundary)
            visible = self.facts[:fact_count]
        ranked,fact_ranked = self._rankings(self.encoder.encode(question),available,visible)
        if policy=='fusion':
            fused = {}
            views = (ranked,fact_ranked)
            if attribute_query and attribute_query!=question:
                views += self._rankings(self.encoder.encode(attribute_query),available,visible)
            for ranked_view in views:
                for source,rank in source_ranks(ranked_view,candidate_limit).items():
                    fused[source] = fused.get(source,0.)+1/(RANK_OFFSET+rank)
            ranked = [(score,self.by_id[source]['seq'],source,None) for source,score in fused.items()]
        else:
            ranked.extend(fact_ranked)
        heads,previous = self._heads(visible) if policy=='linked_atom' else ({},{})
        ranked.sort(key=lambda item:(-item[0],-item[1],item[3] is None))
        selected = {}
        context = ''
        for score,_,source,fact in islice(ranked,candidate_limit):
            if score<=0:
                break
            if fact is None or policy=='atom_full':
                group = [(source,None)]
            elif policy=='linked_atom':
                group = [(item.source,item.quote) for item in (heads[fact.key],previous.get(fact.key),fact)
                         if item is not None]
            else:
                group = [(source,fact.quote)]
            for origin,quote in group:
                excerpts = selected.get(origin)
                if origin in selected and (excerpts is None or quote is None or any(quote in text for text in excerpts)):
                    continue
                addition = None
                if quote is not None:
                    retained = tuple(text for text in excerpts or () if text not in quote)
                    addition = (*retained,quote)
                proposed = dict(selected)
                proposed[origin] = addition
                candidate = self._render(proposed)
                if context_fits(candidate):
                    selected,context = proposed,candidate
        return dict(context=context,sources=self._ordered_sources(selected))

    def _ordered_sources(self, selected):
        return sorted(selected,key=lambda source:self.by_id[source]['seq'])

    def _render(self, selected):
        result = []
        for source in self._ordered_sources(selected):
            row = self.by_id[source]
            excerpts = selected[source]
            if excerpts is not None:
                original = row['content']
                content = '\n'.join(sorted(excerpts,key=original.index))
                row = dict(row,content=content)
            result.append(render_turn(row))
        return '\n'.join(result)
