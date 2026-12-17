"""Read-only companion suggestions for an observed workspace history.

No repository access, file reads or actions on recommended paths. The client
supplies ordered accepted changes, using one instance per owner and project.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

from . import companion as cp, peer_recall as pr, companion_transfer as ct, return_policy as rp

CONFIG = Path(__file__).resolve().parents[1]/'configs/companion-memory.json'
DIGEST = '75ec6c2fb026db2109aa07467968297a99783322506a8c0ad144a7089addc5a0'


@dataclass(frozen=True)
class Suggestion:
    item: str
    score: float
    direct_uses: tuple
    nearby_uses: tuple


@dataclass(frozen=True)
class Recall:
    method: str
    candidates: int
    suggestions: tuple[Suggestion,...]


class CompanionMemory:
    """Keep accepted events, never proposed items. Scores are ranking signals only."""
    def __init__(self):
        raw = CONFIG.read_bytes()
        if sha256(raw).hexdigest()!=DIGEST:
            raise ValueError('Unexpected companion weights')
        self.policy = json.loads(raw)
        if (self.policy['schema']!=1 or self.policy['seen_fields']!=list(cp.FIELDS+pr.FIELDS)
                or self.policy['new_fields']!=list(ct.LABELS)):
            raise ValueError('Incompatible feature order')
        self.index = ct.TransferIndex()
        self.receipts = {}
        self.seen = {}

    @staticmethod
    def _name(key):
        if not isinstance(key,str) or not key.strip() or '\x00' in key:
            raise ValueError('Expected a nonempty artifact identity')
        return key

    def observe(self,event,*,day,paths,deleted=()):
        """Order of calls gives the time boundary. day groups prior events, never sorts them."""
        self._name(event)
        if type(day) is not int or isinstance(paths,(str,bytes)) or isinstance(deleted,(str,bytes)):
            raise ValueError('Expected a day number and sequences of paths')
        paths = sorted({self._name(p) for p in paths})
        removed = sorted({self._name(p) for p in deleted})
        if set(paths).intersection(removed):
            raise ValueError('One path cannot be both observed and removed')
        key = sha256(json.dumps([day,paths,removed],ensure_ascii=True).encode()).digest()
        if event in self.seen:
            if self.seen[event]!=key:
                raise ValueError('Conflicting accepted event')
            return False
        graph = self.index.graph
        tick = graph.tick
        self.index.observe(paths,day=day,deleted=removed)
        self.receipts[tick]=event
        self.receipts.pop(tick-graph.window,None)
        self.seen[event]=key
        return True

    def _witness(self,seed,item):
        graph = self.index.graph
        direct = []
        nearby = []
        for step in reversed(graph.index[item]):
            _,paths = graph.history[step]
            if seed in paths and seed in graph.index and graph.index[seed][0]<=step:
                direct.append(self.receipts[step])
                continue
            alternatives = [p for p in paths if p!=seed and p!=item and p in graph.index
                            and graph.index[p][0]<=step and cp.lexical(seed,p)[13]>.2]
            if alternatives:
                top = min(alternatives,key=lambda p:(-cp.lexical(seed,p)[13],p))
                nearby.append((top,self.receipts[step]))
            if len(nearby)>=3 and len(direct)>=3:
                break
        return tuple(direct[:3]),tuple(nearby[:3])

    def suggest(self,seed,*,limit=3,minimum_score=0.):
        """Use the prefix only. Historical witnesses are examples, not feature attributions."""
        self._name(seed)
        if type(limit) is not int or not 1<=limit<=72 or not 0<=minimum_score<=1:
            raise ValueError('Invalid suggestion budget or cutoff')
        graph = self.index.graph
        if len(graph.index)<10 or graph.tick<200:
            return Recall('warmup',0,())
        if seed in graph.index:
            method = 'seen'
            ids,x = graph.describe(seed)
            x = np.column_stack([x,self.index.peers.extra(seed,ids)])
        else:
            method = 'new'
            ids,x,_ = self.index.describe(seed)
        pack=self.policy[method]
        design=rp.aggregate(x[:,pack['columns']].astype(float),np.array([len(x)]),'point')
        scores=rp.sigmoid(rp.tree_logits(design,pack['tree']))
        selected=np.argsort(-scores,kind='stable')[:limit]
        return Recall(method,len(ids),tuple(Suggestion(ids[j],float(scores[j]),*self._witness(seed,ids[j]))
                     for j in selected if scores[j]>=minimum_score))
