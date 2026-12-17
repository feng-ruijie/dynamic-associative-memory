"""Offline bit check for all candidate scores and chosen references."""
from pathlib import Path
from time import perf_counter
import numpy as np
from .collect import RUN,read,sha,now,save
from .train import matrix
from .predict import score

LOCK = '43d643ba911c91a28b4f5b88d91e1e67b7a7870e512fafb94e87809a28ccd8a5'


def run():
    start = perf_counter()
    cfg = read(RUN/'lock.json')
    assert sha(RUN/'lock.json')==LOCK
    packs = {k:read(RUN/(k+'.trees.json')) for k in cfg['models']}
    x,sizes = matrix('test')
    result,methods = score(x,sizes,cfg,packs,controls=True)
    dest = RUN/'local.npz'
    with dest.open('xb') as out:
        np.savez_compressed(out,**result)
    save(RUN/'audit.json',dict(done=now(),seconds=perf_counter()-start,source=LOCK,local=sha(dest),
          methods=methods,core=sha(Path(__file__)),rows=len(sizes)))
    print(len(sizes),round(perf_counter()-start,2))


def verify():
    rec = read(RUN/'done.json')
    local = read(RUN/'audit.json')
    assert rec['lock']==LOCK==local['source']==sha(RUN/'lock.json')
    assert (RUN/'infer.exit').read_text().strip()=='0'
    assert rec['sha256']==sha(RUN/'decisions.npz') and local['local']==sha(RUN/'local.npz')
    assert rec['methods']==local['methods'] and rec['n']==local['rows']
    with np.load(RUN/'local.npz') as a,np.load(RUN/'decisions.npz') as b:
        assert np.array_equal(a['choices'],b['choices'])
        assert np.array_equal(a['confidence'],b['confidence'])
        return b['choices'],b['confidence'],rec['methods']


if __name__=='__main__':
    assert __debug__
    run()
