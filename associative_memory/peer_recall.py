"""Transfer co-use from sibling paths to candidates that have not met the current file."""
from functools import lru_cache
from math import log1p,sqrt
from collections import defaultdict
import re
import numpy as np

from .companion import shape,common

LEXICAL = ('stem_prefix','stem_suffix','stem_grams','token_overlap','parent_overlap','normalized_end',
           'longest_part','dest_root','seed_root','related_test','normalized_stem','domain_match')
PERSONAL = ('direct_recency','direct_rarity','density','first_context','capped_age')
PEER_NAMES = ('exposures','distinct_partners','hits','fraction','support','rare','age','recency',
              'lift','level','peer_frequency','peer_age','group_hits','group_rate','group_confidence',
              'day_count','same_as_last','ratio','groups')
FIELDS = LEXICAL+PERSONAL+PEER_NAMES
GENERIC = {'src','app','lib','srcs','main','tests','test','testing','docs','pkg','python','packages',
           'internal','public','source','fixtures','spec','dist','examples','example','unit','index'}


@lru_cache(maxsize=80000)
def tokens(path):
    parts,stem,ext,words,t,d,c = shape(path)
    root = path.rpartition('/')[0]
    stem = re.sub(r'(?:^test[_\-.]?|[_\-.]?(?:spec|test)s?$)','',stem)
    grams = frozenset(stem[i:i+3] for i in range(max(0,len(stem)-2)))
    parents = frozenset(parts[:-1])-GENERIC
    lex = frozenset(re.findall('[a-z0-9]+',' '.join(parts[:-1])))-GENERIC
    return root,stem,ext,frozenset(words)|lex,grams,parents,bool(t),parts[0]


def sim(a,b):
    return len(a&b)/sqrt(max(1,len(a)*len(b)))


def lexical(seed,item):
    a,u,ext,w,g,h,s_test,first = tokens(seed)
    b,v,other,x,p,q,t_test,top = tokens(item)
    n = max(len(u),len(v),1)
    return (common(u,v)/n,common(reversed(u),reversed(v))/n,sim(g,p),sim(w,x),sim(h,q),
            float(bool(h and q) and bool(h&q) and (u==v or bool(g&p))),
            max([len(z) for z in w&x],default=0),float(not b),float(not a),
            float(s_test!=t_test and (u==v or bool(h&q))),float(bool(u) and u==v),float(top==first))


class PeerIndex:
    """Rolling directory-to-file memory. Only evidence from events without the anchor."""
    def __init__(self, window=512):
        self.window=window
        self.history={}
        self.members=defaultdict(set)
        self.tick=0
        self.removed={}

    def observe(self,paths,day,deleted=()):
        old = self.tick-self.window
        if old in self.history:
            for parent in self.history.pop(old)[2]:
                self.members[parent].discard(old)
        for path in deleted:
            self.removed[path]=self.tick
        if 0<len(paths)<=30:
            keys = defaultdict(list)
            for path in paths:
                keys[tokens(path)[0]].append(path)
            self.history[self.tick] = day,frozenset(paths),keys
            for k in keys:
                self.members[k].add(self.tick)
        self.tick+=1

    def extra(self,seed,order):
        owner = tokens(seed)[0]
        times = sorted(self.members[owner],reverse=True)
        direct = defaultdict(list)
        sibling = defaultdict(list)
        destinations = defaultdict(list)
        actors = set()
        occurrences = visits = 0
        for step in times:
            day,paths,folders = self.history[step]
            if seed in paths:
                if step<=self.removed.get(seed,-1):
                    continue
                for k in paths:
                    if step>self.removed.get(k,-1):
                        direct[k].append((visits,step,len(paths),day))
                visits+=1
                continue
            actors.update(folders[owner])
            for k in paths:
                if step>self.removed.get(k,-1):
                    # A candidate in this very folder needs some OTHER peer to count.
                    if tokens(k)[0]==owner and len(folders[owner])<2:
                        continue
                    sibling[k].append((occurrences,step,len(paths),day))
            for other in folders:
                if other!=owner:
                    destinations[other].append((occurrences,step,len(paths)))
            occurrences+=1
        out = []
        n = len(actors)
        for k in order:
            paired = direct[k]
            ds = len(paired)
            parent = tokens(k)[0]
            neighbors = sibling[k]
            prior = len(neighbors)
            group = destinations.get(parent,())
            same_group = len(group)
            recent = sum(.8**j for j,_,_,_ in neighbors)
            rarity = sum(1./max(1,size-1) for j,t,size,day in neighbors)
            day_count = len({r[-1] for r in neighbors})
            out.append((*lexical(seed,k),
                sum(.5**j for j,_,_,_ in paired),
                sum(.9**j/max(1,size-1) for j,_,size,_ in paired),
                ds/max(visits,1),float(bool(paired) and paired[-1][0]==visits-1),
                min(8,paired[0][0]) if ds else -1,
                log1p(occurrences),log1p(n),log1p(prior),prior/max(1,occurrences),recent,rarity,
                log1p(self.tick-neighbors[0][1]) if prior else -1.,1./(neighbors[0][0]+1) if prior else 0.,
                (prior+.25)/(occurrences+1.),float(parent==owner),prior/max(1,n),
                prior/max(1,self.tick-neighbors[-1][1]) if prior else 0.,
                log1p(same_group),same_group/max(occurrences,1),sum(.8**i for i,_,_ in group),
                log1p(day_count),float(bool(neighbors) and not neighbors[0][0]),
                (prior+.5)/(prior+ds+1.),log1p(len(destinations))))
        x = np.asarray(out,dtype='f4')
        if x.shape!=(len(order),len(FIELDS)) or not np.isfinite(x).all():
            raise ValueError('Bad peer history')
        return x
