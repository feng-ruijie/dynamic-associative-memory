"""Run frozen cold-start forecasts from numerical signals only."""
from pathlib import Path
from datetime import datetime
from time import perf_counter
import sys,json
import numpy as np
if __package__:
    from .predict import read,sha,rank,raw,rp
else:
    from predict import read,sha,rank,raw,rp


def compute(x,n,heads,lock):
    a,b = lock['start'],lock['second']
    labels = lock['names']
    col = lambda name:x[:,labels.index(name)]
    starts = np.cumsum(n)-n
    rng=np.random.default_rng(7743)
    idx=np.concatenate([s+rng.permutation(k) for s,k in zip(starts,n)])
    shuffled=x.copy()
    shuffled[:,a:]=x[idx,a:]
    no_analogy=x.copy()
    no_analogy[:,b:]=x[idx,b:]
    assert np.array_equal(shuffled[:,:a],x[:,:a])
    scores=dict(frequency=col('freq'),latest=-col('idle'),text=col('text'),paths=col('mass'))
    for key,pack in heads.items():
        scores[key]=raw(x,n,pack)
    scores['shuffled']=raw(shuffled,n,heads['transfer'])
    scores['shuffle_walk']=raw(no_analogy,n,heads['transfer'])
    result = dict(choices=np.stack([rank(z,n) for z in scores.values()],axis=1),
                  values=np.column_stack(list(scores.values())).astype('<f4'))
    return result,list(scores)


def run(root):
    t=perf_counter()
    spec=read(root/'cold.lock.json')
    assert not (root/'source').exists() and not list(root.glob('*.gz'))
    assert all(sha(root/k)==val for k,val in spec['files'].items())
    with np.load(root/'unseen.npz') as z:
        data,names=compute(z['X'],z['sizes'].astype(int),read(root/'heads.json'),spec)
    out=root/'predicted.npz'
    with out.open('xb') as f:
        np.savez_compressed(f,**data)
    rec=dict(n=len(data['choices']),methods=names,lock=sha(root/'cold.lock.json'),output=sha(out),
        seconds=perf_counter()-t,done=datetime.now().astimezone().isoformat(),
        cpu=True,python=sys.version,numpy=np.__version__,api_cny=0,input_tokens=0,output_tokens=0)
    with (root/'done.json').open('x') as f:
        json.dump(rec,f)
    print(rec)


if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
