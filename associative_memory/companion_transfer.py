"""Recover companion artifacts for a new anchor via analogous earlier changes."""
from collections import Counter, defaultdict
from math import log1p,sqrt
import numpy as np
from . import companion as cg, peer_recall as pr

STATIC = ('freq','idle','active_days','last_20','active_span','mean_width','is_root','is_entry','path_length',
          'project_size','seed_depth','seed_is_config','seed_is_doc','seed_length','folder_mass')
ANALOGY = ('paths','recent','mass','same_kind','max','distinct','peer_days','oldest','top_peer','top5',
           'exemplars','current_count','shared_extension','first_match','direct_affinity')
LABELS = cg.DIRECT[:19]+pr.LEXICAL+STATIC+pr.PEER_NAMES+ANALOGY
STATIC_N = len(cg.DIRECT[:19]+pr.LEXICAL+STATIC)
FOLDER_N = STATIC_N+len(pr.PEER_NAMES)


class TransferIndex:
    """One project, confirmed edits only. Never open any identified path."""
    def __init__(self, *, window=512):
        self.graph = cg.CompanionGraph(window=window)
        self.peers = pr.PeerIndex(window=window)

    def observe(self,paths,*,day,deleted=()):
        paths = sorted(set(paths))
        deleted = sorted(set(deleted))
        self.graph.observe(paths,day=day,deleted=deleted)
        self.peers.observe(paths,day,deleted)

    def describe(self,seed):
        g = self.graph
        if seed in g.index:
            raise ValueError('This policy is for new anchors only')
        if len(g.index)<3:
            raise ValueError('Not enough previous observations')
        parent,stem,ext,words,_,_,_,_ = pr.tokens(seed)
        shape = cg.shape(seed)
        folder = {k for k in g.index if pr.tokens(k)[0]==parent}
        frequency = sorted(g.index,key=lambda k:(-len(g.index[k]),-g.index[k][-1],k))
        recency = sorted(g.index,key=lambda k:(-g.index[k][-1],k))
        def similarity(k):
            r = cg.lexical(seed,k)
            p = pr.tokens(k)
            return (r[13]+.15*r[3]+.25*pr.sim(words,p[3])+.40*pr.sim(pr.tokens(seed)[4],p[4]))
        by_name = sorted(g.index,key=lambda k:(-similarity(k),-len(g.index[k]),k))
        # Every historical file can act as a seed, but full graph propagation is
        # capped. No generated relation is subsequently written as feedback.
        via = by_name[:24]
        support = defaultdict(list)
        for i,path in enumerate(via):
            weight = max(.025,similarity(path))
            length = len(g.index[path])
            for key,hits in g._linked(path).items():
                total = len(hits)
                rate = total/length
                recent = g.tick-hits[-1]
                days = {g.history[j][0] for j in hits}
                support[key].append((i,weight,rate,recent,pr.tokens(path)[2]==ext,days,total,pr.tokens(path)[0]==parent))
        def flow(k):
            return sum(weight*rate/sqrt(1.+i) for i,weight,rate,_,_,_,_,_ in support.get(k,()))
        by_link = sorted(support,key=lambda k:(-flow(k),-len(g.index[k]),k))
        simple = list(dict.fromkeys(by_name[:36]+frequency[:18]+recency[:18]+by_name+frequency))[:72]
        extra = list(dict.fromkeys(by_name[:24]+frequency[:12]+recency[:12]+by_link[:24]+by_name+by_link))[:72]
        # Fair ranking pool. Identical for all heads. Separate 72-path recall
        # measurements above distinguish discovery from selection.
        combined = sorted(extra,key=lambda k:(-g.index[k][-1],k))
        peers = self.peers.extra(seed,combined)
        matrix = []
        for row,key in zip(peers,combined,strict=True):
            prefix = cg.lexical(seed,key)
            middle = row[:len(pr.LEXICAL)]
            sibling = row[-len(pr.PEER_NAMES):]
            h = g.index[key]
            episodes = support.get(key,[])
            masses = [weight*rate/sqrt(1.+i) for i,weight,rate,_,_,_,_,_ in episodes]
            dates = set().union(*(e[5] for e in episodes))
            a = (log1p(len(h)),log1p(g.tick-h[-1]),log1p(len({g.history[i][0] for i in h})),
                 log1p(sum(g.tick-i<=20 for i in h)),log1p(h[-1]-h[0]),
                 log1p(sum(len(g.history[i][1]) for i in h)/len(h)),float('/' not in key),
                 float(pr.tokens(key)[1] in ('index','main','__init__')),log1p(len(key)),log1p(len(g.index)),
                 len(shape[0]),shape[5],shape[6],log1p(len(seed)),log1p(len(folder)))
            b = (log1p(len(episodes)),max((1./e[3] for e in episodes),default=0.),sum(masses),
                 sum(m for m,e in zip(masses,episodes) if e[4]),max(masses,default=0.),
                 len(episodes)/len(via),log1p(len(dates)),log1p(max((e[3] for e in episodes),default=0)),
                 float(bool(episodes) and episodes[0][0]==0),sum(e[0]<5 for e in episodes),
                 sum(e[-1] for e in episodes),log1p(sum(e[6] for e in episodes)),
                 sum(e[4] for e in episodes),1./(episodes[0][0]+1) if episodes else 0.,
                 sum(masses)*similarity(key))
            matrix.append((*prefix,*middle,*a,*sibling,*b))
        values = np.array(matrix,dtype='f4')
        if values.shape!=(len(combined),len(LABELS)) or not np.isfinite(values).all():
            raise ValueError('Invalid discovery signals')
        return combined,values,simple
