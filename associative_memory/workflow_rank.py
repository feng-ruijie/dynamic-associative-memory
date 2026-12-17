"""Read-only task continuation by binding workflow cues to observed tool use.

Each episode is a chronological list of user messages with the corresponding
tool names and argument *keys*. No parameter values, results or IDs of the
intended next workflow are used. The ranker never invokes a tool.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import exp, isfinite, log1p, sqrt
from random import Random
import re
import numpy as np


def words(text):
    split=re.sub('([a-z])([A-Z])',r'\1 \2',text)
    return re.findall(r'[a-z0-9]+|[\u3400-\u9fff]',split.casefold())


def overlap(query, text):
    tokens=set(words(text))
    return len(query & tokens)/sqrt(max(1,len(query)*len(tokens)))


def _relative(values):
    a=np.array(values,dtype=float)
    diff=a-a.mean()
    return diff/max(float(a.std()),.01)


@dataclass(frozen=True)
class ScoredUse:
    episode: int
    step: int
    tool: str
    message: float
    combined: float
    lexical: float
    fields: float


class WorkflowMemory:
    """Immutable per-workspace memory; query scores are supplied by a frozen encoder."""
    def __init__(self, history, tools):
        self.tools=tuple(tools)
        if len(set(tools))!=len(tools) or not tools:
            raise ValueError('Invalid candidate list')
        self.episodes=tuple(tuple((turn['message'],tuple((a['name'],tuple(a['keys']))
                            for a in turn['actions'])) for turn in group) for group in history)
        if set(self.tools)!={tool for g in self.episodes for _,acts in g for tool,_ in acts}:
            raise ValueError('Candidates must equal the tools visible in history')
        if any(not any(a for _,a in g) for g in self.episodes):
            raise ValueError('Every history group must have at least one use')

    def _decode(self,query,similarity):
        """Read dense scores in schema, message, message-action, episode order."""
        stream=iter(similarity)
        def take():
            s=next(stream,None)
            if s is None or not isfinite(s):
                raise ValueError('Invalid score vector')
            return float(s)
        direct={t:take() for t in self.tools}
        uses=[]
        cues=[]
        tokens=set(words(query))
        for i,group in enumerate(self.episodes):
            strongest=-1.
            for j,(text,acts) in enumerate(group):
                cue=take()
                strongest=max(strongest,cue)
                for tool,keys in acts:
                    uses.append(ScoredUse(i,j,tool,cue,take(),overlap(tokens,text),
                                         overlap(tokens,' '.join(keys))))
            cues.append((strongest,take()))
        if next(stream,None) is not None:
            raise ValueError('Extra elements in score vector')
        return direct,uses,cues,tokens

    def evidence(self,query,similarity,*,shuffle=None,decay=.85,temperature=.07):
        if not 0<decay<=1 or not 0<temperature or not isfinite(temperature):
            raise ValueError('Invalid usage parameters')
        direct,uses,cues,tokens=self._decode(query,similarity)
        group=defaultdict(list)
        for u in uses:
            group[u.tool].append(u)
        peak=max(.5*(a+b) for a,b in cues)
        weights=[exp((.5*(a+b)-peak)/temperature) for a,b in cues]
        # Same static signals even when shuffling: only rewire the extra
        # associations, keeping total tool counts and every episode size fixed.
        bindings=[u.tool for u in uses]
        if shuffle is not None:
            Random(shuffle).shuffle(bindings)
        association=defaultdict(list)
        hist_counts=Counter()
        for u,m in zip(uses,bindings,strict=True):
            association[m].append(u)
            hist_counts[u.episode]+=1
        table={}
        for tool in self.tools:
            history=group[tool]
            linked=association[tool]
            mass=Counter()
            for u in linked:
                mass[u.episode]+=1
            evidence=sum(weights[g]*v/hist_counts[g] for g,v in mass.items())
            age=sum(weights[u.episode]*(decay**(len(self.episodes[u.episode])-u.step-1))
                    for u in linked)
            coactivation=sum(weights[u.episode]*exp(min(0.,(u.message-peak)/temperature))
                             for u in linked)
            table[tool]=dict(
                tool=direct[tool], interaction=max(u.combined for u in history),
                request=max(u.message for u in history), schema_overlap=max(u.fields for u in history),
                lexical=max(u.lexical for u in history), name_overlap=overlap(tokens,tool),
                named=float(bool(words(tool)) and ' '+' '.join(words(tool))+' ' in ' '+' '.join(words(query))+' '),
                episode=max(cues[u.episode][1] for u in history),
                prior_cue=max(cues[u.episode][0] for u in history),
                times=log1p(len(history)),groups=log1p(len({u.episode for u in history})),
                association=evidence, persistence=log1p(age), routing=log1p(coactivation),
                matched_frequency=sum(weights[g]*log1p(v) for g,v in mass.items()),
                first_link=max(weights[u.episode]/(u.step+1) for u in linked),
                specificity=max(weights[g]/sqrt(hist_counts[g]) for g in mass),
                # Local transitions, independent of the insertion order of other episodes.
                last_link=max(weights[u.episode] if u.step==len(self.episodes[u.episode])-1 else 0.
                              for u in linked))
        return table


CONTENT=('tool','interaction','request','schema_overlap','lexical','name_overlap','named',
         'episode','prior_cue')
FREQUENCY=('times','groups')
ASSOCIATION=('association','persistence','routing','matched_frequency','first_link','specificity','last_link')
FEATURES=CONTENT+FREQUENCY+ASSOCIATION


def features(table):
    return np.stack([_relative([row[k] for row in table.values()]) for k in FEATURES],axis=1)


def rank(table,weights):
    if set(weights)-set(FEATURES):
        raise ValueError('Unknown ranking feature')
    w=np.array([weights.get(k,0.) for k in FEATURES],dtype=float)
    if not np.isfinite(w).all():
        raise ValueError('Invalid weights')
    scores=features(table)@w
    return sorted(zip(table,scores.tolist()),key=lambda z:(-round(z[1],12),z[0]))
