"""Frozen raw-turn scores, reusable across arms. Matches the first Friends protocol."""
from collections import Counter, defaultdict
from math import log1p
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from associative_memory.evidence import _terms
if __package__:
    from .common import *
else:
    from common import *


class RawIndex:
    def __init__(self, turns):
        self.ids=list(turns)
        self.corpus={k:render(t) for k,t in turns.items()}
        self.sessions=defaultdict(list)
        self.index=defaultdict(list)
        counts=[]
        for i,(m,text) in enumerate(self.corpus.items()):
            self.sessions[turns[m]['session']].append(m)
            bag=Counter(_terms(text))
            counts.append(sum(bag.values()))
            for term,f in bag.items():
                self.index[term].append((i,f))
        self.size=len(counts)
        avg=sum(counts)/self.size
        self.norm=[1.2*(.25+.75*n/avg) for n in counts]
        self.lexical_tie=sorted(range(self.size),key=lambda i:self.ids[i])
        self.tie=np.asarray(self.lexical_tie)

    def score(self,text,dense):
        lex=np.zeros(self.size)
        for term in sorted(set(_terms(text))):
            hits=self.index.get(term,())
            idf=log1p((self.size-len(hits)+.5)/(len(hits)+.5))
            for i,f in hits:
                lex[i]+=idf*f*2.2/(f+self.norm[i])
        full=np.zeros(self.size)
        for weight,signal in ((.75,dense),(.25,lex)):
            idx=self.tie[np.argsort(-signal[self.tie],kind='stable')]
            ids=idx[signal[idx]>0]
            full[ids]+=weight*15/(15+np.arange(len(ids)))
        direct=self.tie[np.argsort(-full[self.tie],kind='stable')[:48]]
        base={self.ids[i]:float(full[i]) for i in direct}
        seeds={k:v for k,v in list(base.items())[:10] if v>0}
        adj={}
        for m,w in seeds.items():
            s,t=m.split(':')
            for j in (int(t)-1,int(t)+1):
                v=f'{s}:{j}'
                if v in self.corpus:
                    adj[v]=max(adj.get(v,0),.56*w)
        return base,seeds,adj,full


def get_turns(folder,ns):
    text=folder/(ns+'.txt')
    if text.exists():
        return parse(text.read_text(encoding='utf8'))[0]
    from scripts.friends_bench.prepare import source
    return parse(source('corpus/DialSim-'+ns+'.txt').read_text(encoding='utf8'))[0]


def cache(folder,ns,part):
    started=perf_counter()
    rows=read(folder/f'{ns}.{part}.json')
    vectors=np.load(folder/f'{ns}.similarity.npy',allow_pickle=False)
    turns=get_turns(folder,ns)
    assert vectors.shape==(300,len(turns))
    idx=RawIndex(turns)
    cases=[]
    offset=0 if part=='train' else 300-len(rows)
    scores=[]
    for i,row in enumerate(rows):
        q=question(row['prompt'] if part=='train' else row['input_prompt'])
        base,seeds,adj,s=idx.score(q,vectors[offset+i])
        scores.append(s)
        cases.append(dict(id=row.get('id',row.get('test_idx')),question=q,direct=base,seeds=seeds,adj=adj))
    dest=folder/(ns+'.'+part+'.rank')
    np.save(str(dest)+'.npy',np.stack(scores),allow_pickle=False)
    write(Path(str(dest)+'.json'),dict(rows=cases,seconds=perf_counter()-started,
          sources={n:digest(folder/n) for n in [ns+'.similarity.npy',ns+'.'+part+'.json']},
          scores=digest(Path(str(dest)+'.npy')),engine=digest(Path(__file__))))
    print(ns,part,len(cases),perf_counter()-started)


def load(folder,ns,part):
    prefix=folder/(ns+'.'+part+'.rank')
    record=read(Path(str(prefix)+'.json'))
    assert record['engine']==digest(Path(__file__))
    assert all(digest(folder/k)==v for k,v in record['sources'].items())
    assert digest(Path(str(prefix)+'.npy'))==record['scores']
    return record['rows'],np.load(Path(str(prefix)+'.npy'),allow_pickle=False)


if __name__=='__main__':
    cache(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3])
