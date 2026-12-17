"""Cold starts: reveal one added path never active in the prefix and predict existing companions."""
from collections import Counter
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import gzip,json,sys
import numpy as np
from associative_memory import companion_transfer as tr
from .collect import GROUPS,SOURCE,slug,sha,read,save,now
from .cohort import TEST,OUT,SOURCE as NOVEL
from .extension import SOURCE as NEXT,EXTRA
from .prepare import LAG,MAX_WIDTH

SETS=dict(train=GROUPS['train']+EXTRA,validate=GROUPS['validate'],unseen=TEST)
SEED = 820155


def path(repo):
    folder = SOURCE if repo in GROUPS['train']+GROUPS['validate'] else NEXT if repo in EXTRA else NOVEL
    return folder/(slug(repo)+'.jsonl')


def records(repo):
    history = tr.TransferIndex()
    source = path(repo)
    assert sha(source)==read(source.with_suffix('.json'))['data']
    with source.open(encoding='utf8') as f:
        for index,line in enumerate(f):
            commit,ts,changes = json.loads(line)
            active = history.graph.index
            present = sorted({p for op,p in changes if op!='D'})
            deleted = sorted({p for op,p in changes if op=='D'})
            new = sorted({p for op,p in changes if op=='A' and p not in active})
            if index>=LAG and new and len(active)>=10 and len(present)<=MAX_WIDTH:
                digest = sha256(f'{SEED}/{repo}/{commit}'.encode()).hexdigest()
                cue = new[int(digest,16)%len(new)]
                ids,x,simple = history.describe(cue)
                assert len(simple)==len(ids) and set(ids)<=active.keys() and cue not in active
                gold = sorted(set(present)&active.keys())
                yield dict(repo=repo,step=index,commit=commit,seed=cue,order=ids,baseline=simple,
                           n=len(ids),eligible=gold,all_targets=sorted(set(present)-{cue}),
                           roster=len(active),first_in_folder=not any(tr.pr.tokens(k)[0]==tr.pr.tokens(cue)[0]
                                                                   for k in active)),x
            history.observe(present,day=ts//86400,deleted=deleted)


def build(part):
    t = perf_counter()
    rows,mats = [],[]
    counts = Counter()
    for repo in SETS[part]:
        for row,x in records(repo):
            rows.append(row)
            mats.append(x)
            counts[repo]+=1
        print(part,repo,counts[repo],round(perf_counter()-t,1),flush=True)
    y = OUT/(part+'.cold.gz')
    with gzip.open(y,'xt',compresslevel=5,encoding='utf8') as f:
        for row in rows:
            f.write(json.dumps(row,separators=(',',':'))+'\n')
    x = np.vstack(mats)
    out = OUT/(part+'.npz')
    with out.open('xb') as f:
        np.savez_compressed(f,X=x,sizes=np.array([r['n'] for r in rows],dtype='u1'))
    save(OUT/(part+'.meta.json'),dict(n=len(rows),shape=x.shape,seconds=perf_counter()-t,done=now(),
              code=sha(Path(__file__)),source=sha(Path(tr.__file__)),counts=counts,output=sha(out),
              fields=list(tr.LABELS),labels=sha(y)))
    print(part,len(rows),out.stat().st_size,flush=True)


def load(part):
    y = OUT/(part+'.cold.gz')
    info = read(OUT/(part+'.meta.json'))
    assert sha(y)==info['labels'] and info['source']==sha(Path(tr.__file__))
    with gzip.open(y,'rt',encoding='utf8') as f:
        return list(map(json.loads,f))


def arrays(part):
    data = OUT/(part+'.npz')
    assert sha(data)==read(OUT/(part+'.meta.json'))['output']
    with np.load(data) as z:
        return z['X'],z['sizes'].astype(int)


if __name__=='__main__':
    assert __debug__
    build(sys.argv[1])
