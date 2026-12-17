"""Rebuild candidate features exactly from first-parent prefixes, with sibling evidence."""
from pathlib import Path
from itertools import groupby
from time import perf_counter
import json,gzip,sys
import numpy as np
from associative_memory import peer_recall as pr, companion as cp
from .collect import GROUPS,RUN,SOURCE,sha,now,save,read,slug
from .extension import EXTRA,MORE,SOURCE as OTHER


def load(part):
    root = MORE if part=='fresh' else RUN
    assert sha(root/(part+'.labels.gz'))==read(root/(part+'.design.json'))['labels']
    with gzip.open(root/(part+'.labels.gz'),'rt',encoding='utf8') as f:
        return list(map(json.loads,f))


def extra(part):
    t = perf_counter()
    root = OTHER if part=='fresh' else SOURCE
    rows = load(part)
    matrices = []
    for repo,g in groupby(rows,key=lambda r:r['repo']):
        history = pr.PeerIndex()
        selected = {r['step']:r for r in g}
        path = root/(slug(repo)+'.jsonl')
        assert sha(path)==read(path.with_suffix('.json'))['data']
        with path.open(encoding='utf8') as f:
            for step,line in enumerate(f):
                commit,tick,changes = json.loads(line)
                if step in selected:
                    row=selected[step]
                    assert commit==row['commit']
                    matrices.append(history.extra(row['seed'],row['order']))
                history.observe(sorted({p for k,p in changes if k!='D'}),tick//86400,
                                sorted({p for k,p in changes if k=='D'}))
    assert len(rows)==len(matrices)
    path = MORE/(part+'.extra.npz')
    with path.open('xb') as f:
        np.savez_compressed(f,X=np.vstack(matrices))
    save(MORE/(part+'.extra.json'),dict(n=len(rows),fields=list(pr.FIELDS),
              done=now(),seconds=perf_counter()-t,data=sha(path),script=sha(Path(__file__)),
              engine=sha(Path(pr.__file__)),base=sha(Path(cp.__file__))))
    print(part,len(rows),round(perf_counter()-t,2),path.stat().st_size,flush=True)


def matrix(part):
    root=MORE if part=='fresh' else RUN
    path=MORE/(part+'.extra.npz')
    base=root/(part+'.npz')
    assert sha(base)==read(root/(part+'.design.json'))['matrix']
    assert sha(path)==read(MORE/(part+'.extra.json'))['data']
    with np.load(path) as a,np.load(base) as b:
        return np.column_stack([b['X'],a['X']]),b['sizes'].astype(int)


if __name__=='__main__':
    assert __debug__
    extra(sys.argv[1])
