"""Sparse online history of co-used project artifacts. Paths are opaque, never opened."""
from __future__ import annotations

from collections import defaultdict,deque,Counter
from functools import lru_cache
from math import log1p,sqrt
import re
import numpy as np

DIRECT = ('same_dir','same_leaf','same_stem','same_suffix','same_top','same_test_role','is_test',
          'is_doc','is_config','seed_test','same_module','path_overlap','word_overlap','text',
          'prefix','suffix','depth_diff','depth','leaf_length','candidate_frequency',
          'candidate_age','candidate_days','candidate_rate','candidate_recent','seed_frequency',
          'seed_age','seed_days','seed_recent','roster','candidate_width','first_age')
PAIR = ('count','association','cosine','jaccard','lift','days','seed_share','other_share','narrow')
ORDER = ('decay','day_decay','reciprocal_age','last_together','distance','seed_since','other_since',
         'seed_misses','seed_hit2','seed_hit4','seed_hit8','trend','latest_size','exclusive',
         'multi_rate','reappearance','age_share','max_streak','last_burst','last_width')
BRIDGE = ('hubs','walk','walk_peak','relay','direct_plus_bridge')
FIELDS = DIRECT+PAIR+ORDER+BRIDGE

@lru_cache(maxsize=65536)
def shape(path):
    parts = path.casefold().split('/')
    leaf = parts[-1]
    stem,sep,ext = leaf.rpartition('.')
    if not sep:
        stem,ext = leaf,''
    words = set(re.findall('[a-z0-9]+',re.sub('([a-z])([A-Z])',r'\1 \2',path.split('/')[-1]).lower()))
    words -= {ext,'test','tests','spec','specs','__init__','init','index','src','lib','py'}
    flags = set(re.findall('[a-z0-9]+',path.casefold()))
    test = bool({'test','tests','spec','specs','testing','__tests__','fixtures'} & flags or stem.endswith('test'))
    doc = bool({'doc','docs','documentation'} & flags or ext in ('md','mdx','rst','adoc'))
    config = ext in ('yaml','yml','toml','cfg','ini','json','jsonc','lock','xml')
    return parts,stem,ext,words,test,doc,config


def common(left,right):
    n = 0
    for a,b in zip(left,right):
        if a!=b:
            break
        n+=1
    return n


@lru_cache(maxsize=200000)
def lexical(seed, item):
    a,src,ext,w,s_test,_,_ = shape(seed)
    b,dst,other,x,t_test,doc,config = shape(item)
    prefix = common(a[:-1],b[:-1])
    suffix = common(reversed(a[:-1]),reversed(b[:-1]))
    path = len(set(a[:-1])&set(b[:-1]))/max(1,len(set(a[:-1])|set(b[:-1])))
    overlap = len(w&x)/sqrt(max(1,len(w)*len(x)))
    module = w==x and bool(w)
    sim = 3.*module+overlap+path+.5*(a[:-1]==b[:-1])+.2*(other==ext)
    return (a[:-1]==b[:-1],a[-1]==b[-1],src==dst and bool(src),other==ext and bool(ext),a[0]==b[0],
            s_test==t_test,t_test,doc,config,s_test,module,path,overlap,sim,
            prefix,suffix,abs(len(a)-len(b)),len(b),len(b[-1]))


class CompanionGraph:
    """Update on a confirmed change, after making any prediction from its prefix."""
    def __init__(self, *, window=512, max_width=30, budget=72):
        if min(window,max_width,budget)<2:
            raise ValueError('Bad retrieval bounds')
        self.window,self.max_width,self.budget=window,max_width,budget
        self.tick = 0
        self.history = {}
        self.index = defaultdict(deque)
        self.terms = defaultdict(set)

    def _retire(self,path):
        self.index.pop(path,None)
        for term in shape(path)[3]:
            self.terms[term].discard(path)

    def observe(self,paths,*,day,deleted=()):
        paths = tuple(dict.fromkeys(paths))
        if not isinstance(day,int) or any(not isinstance(p,str) or not p for p in paths):
            raise ValueError('Invalid observation')
        expired = self.tick-self.window
        for path in self.history.pop(expired, (None,()))[1]:
            values = self.index.get(path)
            if values and values[0]==expired:
                values.popleft()
                if not values:
                    self._retire(path)
        for path in deleted:
            self._retire(path)
        if 0<len(paths)<=self.max_width:
            self.history[self.tick] = day,paths
            for item in paths:
                if item not in self.index:
                    for word in shape(item)[3]:
                        self.terms[word].add(item)
                self.index[item].append(self.tick)
        self.tick+=1

    def _linked(self,seed):
        pairs = defaultdict(list)
        for step in self.index.get(seed,()):
            for dest in self.history[step][1]:
                # A deleted and later re-created name starts a new generation.
                if dest!=seed and dest in self.index and self.index[dest][0]<=step:
                    pairs[dest].append(step)
        return pairs

    def describe(self,seed):
        if not seed or seed not in self.index:
            return [],np.empty((0,len(FIELDS)),dtype='f4')
        ticks = list(self.index[seed])
        candidates = self.index.keys()-{seed}
        by_word = set()
        for word in shape(seed)[3]:
            by_word.update(self.terms[word])
        by_word.discard(seed)
        def freq(k):
            return -len(self.index[k]),-self.index[k][-1],k
        def recent(k):
            return -self.index[k][-1],k
        linked = self._linked(seed)
        inverse = {step:len(ticks)-1-j for j,step in enumerate(ticks)}
        rel = {k:sum(.80**inverse[i] for i in values) for k,values in linked.items()}
        ranked = sorted(linked,key=lambda k:(-rel[k],-len(linked[k]),k))
        bridges = defaultdict(list)
        for via in ranked[:10]:
            v = self.index[via]
            for dest, hits in self._linked(via).items():
                if dest==seed:
                    continue
                score = rel[via]*len(hits)/(len(v)*sqrt(len(self.index[dest])))
                bridges[dest].append(score)
        recall = sorted(bridges,key=lambda k:(-sum(bridges[k]),k))
        others = sorted(linked,key=lambda k:(-len(linked[k]),-linked[k][-1],k))
        name = sorted(by_word,key=lambda k:(-lexical(seed,k)[13],*freq(k)))
        nearby = sorted(candidates,key=recent)
        popular = sorted(candidates,key=freq)
        pool = list(dict.fromkeys(ranked[:16]+others[:12]+name[:16]+popular[:10]+nearby[:10]+
                                  recall[:8]+ranked+name+nearby))[:self.budget]
        pool.sort(key=recent)
        m = len(ticks)
        dates = {self.history[i][0] for i in ticks}
        seed_days = {d:r for r,d in enumerate(dict.fromkeys(self.history[i][0] for i in reversed(ticks)))}
        now = self.tick
        features = []
        for item in pool:
            h = self.index[item]
            n = len(h)
            co = linked.get(item,())
            k = len(co)
            latest = co[-1] if co else -1
            since = inverse[latest] if co else m
            widths = [len(self.history[i][1]) for i in co]
            dc = {self.history[i][0] for i in co}
            spec = sum(1./(w-1) for w in widths)
            other_gap = sum(s>latest for s in h)
            bits = set(co)
            def rate(span):
                return sum(i in bits for i in ticks[-span:])/min(m,span)
            run = longest = 0
            for i in ticks:
                run = (run+1) if i in bits else 0
                longest = max(longest,run)
            hops = bridges.get(item,())
            row = (*lexical(seed,item),log1p(n),log1p(now-h[-1]),
                log1p(len({self.history[i][0] for i in h})),n/min(now,self.window),
                log1p(sum(now-i<=20 for i in h)),log1p(m),log1p(now-ticks[-1]),log1p(len(dates)),
                log1p(sum(now-i<=20 for i in ticks)),log1p(len(self.index)),
                log1p(sum(len(self.history[i][1]) for i in h)/n),log1p(now-h[0]),
                k,float(bool(k)),k/sqrt(n*m),k/(n+m-k),k*min(now,self.window)/(n*m),len(dc),
                k/m,k/n,spec,rel.get(item,0.),sum(.80**seed_days[d] for d in sorted(dc)),
                1./(now-latest) if k else 0.,float(latest==ticks[-1]),log1p(now-latest) if k else -1.,
                log1p(since),log1p(other_gap),since/m,rate(2),rate(4),rate(8),rate(4)-k/m,
                1./widths[-1] if k else 0.,float(n==k),spec/m,log1p(co[-1]-co[0]) if k else 0.,
                (now-h[-1])/(now-latest) if k else 0.,longest,run,widths[-1] if k else -1.,
                len(hops),sum(hops),max(hops,default=0.),sum(hops)/(1.+len(hops)),float(k and bool(hops)))
            features.append(row)
        x = np.asarray(features,dtype='f4').reshape(len(features),len(FIELDS))
        if not np.isfinite(x).all():
            raise ValueError('Invalid companion features')
        return pool,x
