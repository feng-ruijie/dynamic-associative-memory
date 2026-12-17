"""Sparse, query-conditioned associations between evidence and past responses.

Every observation binds a request, the items that were displayed together and
a response memory. Responses are plain strings; references are not accepted.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import expm1, isfinite, log1p, sqrt
from random import Random
import re
import unicodedata


def terms(text):
    return re.findall(r"[a-z0-9]+|[\u3400-\u9fff]",unicodedata.normalize('NFKC',text).casefold())


@dataclass(frozen=True)
class Use:
    request: str
    step: int
    note: str
    question: str
    response: str
    displayed: tuple[str,...]


class TraceIndex:
    """Index past cue-response associations, collapsing policy replicas per event."""
    def __init__(self, documents, observations, *, retention=.998):
        if not 0 < retention <= 1:
            raise ValueError('Retention must be in (0,1]')
        self.retention=retention
        self.rows=tuple(observations)
        self.ids=tuple(e.note for e in self.rows)
        if len(set(self.ids))!=len(self.ids):
            raise ValueError('Duplicate response ID')
        steps={}
        for e in self.rows:
            if e.step<0 or steps.setdefault(e.request,e.step)!=e.step:
                raise ValueError('Inconsistent request step')
            if len(set(e.displayed))!=len(e.displayed) or not set(e.displayed)<=documents.keys():
                raise ValueError('Repeated or missing source')
        if len(set(steps.values()))!=len(steps):
            raise ValueError('Repeated step')
        self.last=max(steps.values(),default=0)
        self.words={k:set(terms(text)) for k,text in documents.items()}
        df=Counter(t for w in self.words.values() for t in w)
        self.idf={t:log1p((1+len(documents))/(1+n)) for t,n in df.items()}
        self.qterms={e.request:set(terms(e.question)) for e in self.rows}
        self.novel={e.note:set(terms(e.response))-self.qterms[e.request] for e in self.rows}
        self.postings=defaultdict(list)
        self.quality={}
        self.link={}
        self.pair_counts=Counter()
        self.popularity=Counter()
        self.emissions=defaultdict(set)
        for e in self.rows:
            self.emissions[e.request].add(e.note)
        # IDF comes exclusively from raw text. No test questions enter these statistics.
        for e in self.rows:
            novel=self.novel[e.note]
            cue=self.qterms[e.request]
            pool={}
            observed=set()
            for mid in e.displayed:
                words=self.words[mid]
                shared=words & novel
                if shared:
                    observed.update(shared)
                    mass=sum(self.idf[t] for t in sorted(shared))
                    context=sum(self.idf[t] for t in sorted(words & cue))
                    pool[mid]=(mass*(1+min(context/12,1.5)))/sqrt(len(words)+6)
            support=sum(self.idf[t] for t in sorted(observed))
            total=sum(self.idf.get(t,3.) for t in sorted(novel))
            self.quality[e.note]=support/max(1.,total)
            peak=max(pool.values(),default=1.)
            best=sorted(pool,key=lambda m:(-pool[m],m))[:5]
            self.link[e.note]={m:pool[m]/peak for m in best}
            for m in best:
                self.postings[m].append(e.note)
        for request,notes in self.emissions.items():
            sources=set(m for n in notes for m in self.link[n])
            self.popularity.update(sources)
            for anchor in sources:
                for target in sources:
                    if anchor<target:
                        self.pair_counts[anchor,target]+=1
        self._by_id={e.note:e for e in self.rows}

    def signals(self, query_similarity, note_similarity, seeds, *, shuffle=None):
        """Score prior notes with and without the correspondence of co-used items.

        Query similarity retrieves whole episodes independently of the current
        direct seeds. Propagation can use sources recalled from those episodes.
        The shuffled control preserves slates, their multiplicities and text.
        """
        if not self.rows:
            return {}
        if any(not isfinite(query_similarity[e.request]) or not isfinite(note_similarity[e.note])
               for e in self.rows):
            raise ValueError('Nonfinite similarity')
        linked=list(self.ids)
        if shuffle is not None:
            Random(shuffle).shuffle(linked)
        mapping=dict(zip(self.ids,linked))
        cues=defaultdict(dict)
        for e in self.rows:
            sim=max(0.,(min(1.,query_similarity[e.request])-.65)/.35)
            if not sim:
                continue
            value=sim**2*self.retention**(self.last-e.step)
            for m,w in self.link[mapping[e.note]].items():
                cues[m][e.request]=max(cues[m].get(e.request,0.),value*w)
        result={}
        for e in self.rows:
            k=e.note
            link=self.link[mapping[k]]
            signal=0.
            freq=0.
            corroboration=0.
            for m,w in link.items():
                nearby=cues.get(m,{})
                # Leave this entire request out of its own corroboration.
                mass=sum(v for req,v in sorted(nearby.items()) if req!=e.request)
                context=-expm1(-mass)
                direct=max(0.,seeds.get(m,0.))
                neighbors=0.
                for n,v in link.items():
                    if m==n:
                        continue
                    times=self.pair_counts[tuple(sorted((n,m)))]
                    if times<2:
                        continue
                    other=sum(t for req,t in sorted(cues.get(n,{}).items()) if req!=e.request)
                    neighbors=max(neighbors,v*(-expm1(-other))*(1.-1./times))
                signal=max(signal,w*max(direct,context,neighbors))
                corroboration=max(corroboration,w*neighbors)
                freq=max(freq,w*(1.-1./max(1,self.popularity[m])))
            query=max(0.,min(1.,float(query_similarity[e.request])))
            response=max(0.,min(1.,float(note_similarity[k])))
            result[k]=dict(query=query,response=response,quality=self.quality[k],
                           active=signal,co_use=corroboration,frequency=freq)
        return result

    def retrieve(self, query_similarity, note_similarity, seeds, *, mode='paired',
                 shuffle_seed=283, limit=4, protected=(), relevance=None):
        """Rank an identical bank, then nominate evidence for the winning response.

        Static search uses both the historical question and answer, including
        exact task matches. All active methods see the same stored candidates.
        Frequency ignores the link to the retrieved request. Shuffling permutes
        complete slates, keeping individual item counts and degrees intact.
        """
        if mode not in {'static','paired','frequency','shuffled','rerank_only'}:
            raise ValueError('Unknown comparison')
        if limit<0:
            raise ValueError('Negative limit')
        if not self.rows:
            return dict(note=None,sources=[],ranking=[])
        permutation=shuffle_seed if mode=='shuffled' else None
        features=self.signals(query_similarity,note_similarity,seeds,shuffle=permutation)
        def value(f):
            base=.4*f['query']+.6*f['response']
            if mode=='static':
                return base
            if mode=='frequency':
                return base+.06*f['frequency']
            return base+.10*f['active']+.06*f['co_use']
        ranking=sorted(((value(f),k) for k,f in features.items()),key=lambda p:(-p[0],p[1]))
        top=ranking[0][1]
        result=dict(note=top,sources=[],ranking=ranking[:5],features=features[top])
        if not limit or mode in ('static','rerank_only'):
            return result
        protected=set(protected)
        affinity={}
        if mode=='frequency':
            peak=max(self.popularity.values(),default=1)
            affinity={mid:count/peak for mid,count in self.popularity.items() if mid not in protected}
        else:
            linked=list(self.ids)
            if permutation is not None:
                Random(permutation).shuffle(linked)
            mass=defaultdict(dict)
            for k,link in zip(self.ids,linked):
                f=features[k]
                # Only the most relevant earlier requests can originate
                # additional cues. The original direct top hits are protected.
                if f['query']<.67:
                    continue
                e=self._by_id[k]
                recency=self.retention**(self.last-e.step)
                proximity=((f['query']-.67)/.33)**2
                for mid,w in self.link[link].items():
                    if mid in protected:
                        continue
                    v=recency*proximity*w*(.25+.75*f['quality'])*(1+f['co_use'])
                    mass[mid][e.request]=max(mass[mid].get(e.request,0.),v)
            affinity={m:sum(v.values())/sqrt(self.popularity[m]) for m,v in mass.items()}
        if relevance is not None:
            # Retain an absolute relevance requirement for every intervention,
            # including the popularity control. Never pad with a random link.
            best=max(relevance.values(),default=0.)
            affinity={m:float(relevance[m])+.20*(-expm1(-v)) for m,v in affinity.items()
                      if v>0 and relevance.get(m,0.)>max(0.,.65*best)}
        result['sources']=[(m,affinity[m]) for m in
                           sorted(affinity,key=lambda m:(-affinity[m],m))[:limit] if affinity[m]>0]
        return result
