"""One revealed previously seen file per first-parent change; predict co-edited companions."""
from pathlib import Path
from time import perf_counter
from collections import Counter
from hashlib import sha256
import json,sys,gzip
import numpy as np

from associative_memory import companion as cp
from .collect import GROUPS,RUN,SOURCE,slug,read,sha,save,now

LAG = 200
MAX_WIDTH = 30

def examples(repo):
    source = SOURCE/(slug(repo)+'.jsonl')
    assert sha(source)==read(source.with_suffix('.json'))['data']
    graph = cp.CompanionGraph()
    for step,line in enumerate(source.open(encoding='utf8')):
        commit,tick,changes = json.loads(line)
        touched = sorted({path for op,path in changes if op!='D'})
        removed = sorted({path for op,path in changes if op=='D'})
        history = graph.index.keys()
        anchors = sorted(set(touched)&history)
        if step>=LAG and anchors and len(history)>=10 and 1<=len(touched)<=MAX_WIDTH:
            # Commit hash used by sampler only, not a feature of any ranker.
            number = int(sha256(('one-file-v2/'+repo+'/'+commit).encode()).hexdigest(),16)
            seed = anchors[number%len(anchors)]
            order,x = graph.describe(seed)
            assert seed not in order and set(order)<=history
            target = set(touched)-{seed}
            prior = sorted(target&history)
            connected = sorted(target&set(graph._linked(seed)))
            seed_type = cp.shape(seed)
            label = dict(repo=repo,commit=commit,step=step,seed=seed,n=len(order),
                targets=sorted(target),eligible=prior,linked=connected,order=order,
                test_targets=sorted(p for p in prior if cp.shape(p)[4]),
                seed_source=not any(seed_type[4:]),roster=len(history)-1,anchor_options=len(anchors))
            yield label,x
        graph.observe(touched,day=tick//86400,deleted=removed)


def build(part):
    t=perf_counter()
    rows = []
    mats = []
    sizes = Counter()
    for repo in GROUPS[part]:
        start = perf_counter()
        for row,x in examples(repo):
            rows.append(row)
            mats.append(x)
            sizes[repo]+=1
        print(part,repo,sizes[repo],round(perf_counter()-start,1),flush=True)
    array = np.vstack(mats)
    shape = np.asarray([r['n'] for r in rows],dtype='u1')
    raw = RUN/(part+'.labels.gz')
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=5) as out:
        for row in rows:
            out.write(json.dumps(row,separators=(',',':'))+'\n')
    dest = RUN/(part+'.npz')
    with dest.open('xb') as f:
        np.savez_compressed(f,X=array,sizes=shape)
    meta = dict(done=now(),seconds=perf_counter()-t,repo_counts=sizes,rows=len(rows),shape=array.shape,
            matrix=sha(dest),labels=sha(raw),script=sha(Path(__file__)),core=sha(Path(cp.__file__)),
            columns=list(cp.FIELDS),acquisition=sha(RUN/'acquisition.json'),dtype='float32')
    save(RUN/(part+'.design.json'),meta)
    print(part,len(rows),array.shape,round(meta['seconds'],1),dest.stat().st_size,flush=True)


def load(part):
    info=read(RUN/(part+'.design.json'))
    assert info['core']==sha(Path(cp.__file__)) and info['script']==sha(Path(__file__))
    path=RUN/(part+'.labels.gz')
    assert sha(path)==info['labels']
    with gzip.open(path,'rt',encoding='utf8') as f:
        return [json.loads(line) for line in f]


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in GROUPS
    build(sys.argv[1])
