"""Numerical-only ranking and a within-positive-edge strength permutation."""
from pathlib import Path
from time import perf_counter
from datetime import datetime
import json,sys
import numpy as np
if __package__:
    from .predict import rank,raw,sha,read
else:
    from predict import rank,raw,sha,read


def infer(x,sizes,models):
    outputs = {k:rank(raw(x,sizes,m),sizes) for k,m in models.items()}
    signal=models['occurrences']['columns'][-1]
    swap=x.copy()
    rng=np.random.default_rng(443581)
    starts=np.cumsum(sizes)-sizes
    changed=np.zeros(len(sizes),dtype='i1')
    for i,(j,n) in enumerate(zip(starts,sizes)):
        positive=np.flatnonzero(x[j:j+n,signal]>0)+j
        if len(positive)<2:
            continue
        counts=x[positive,signal]
        changed[i] = int(counts.min()<counts.max())
        swap[positive,signal]=rng.permutation(counts)
    assert np.array_equal(x[:,signal]>0,swap[:,signal]>0)
    outputs['rewired_count']=rank(raw(swap,sizes,models['occurrences']),sizes)
    return dict(choices=np.stack(list(outputs.values()),axis=1),multiple=changed),list(outputs)


def run(root):
    lock=read(root/'strength.lock.json')
    assert not list(root.glob('*.gz')) and all(sha(root/k)==v for k,v in lock['files'].items())
    models={k:read(root/(k+'.trees.json')) for k in lock['methods']}
    for part in ('test','fresh'):
        t=perf_counter()
        with np.load(root/(part+'.npz')) as z:
            data,methods=infer(z['X'],z['sizes'].astype(int),models)
        file=root/(part+'.predicted.npz')
        with file.open('xb') as out:
            np.savez_compressed(out,**data)
        record=dict(n=len(data['choices']),seconds=perf_counter()-t,methods=methods,
                      done=datetime.now().astimezone().isoformat(),output=sha(file),
                      lock=sha(root/'strength.lock.json'),api_cny=0,input_tokens=0,output_tokens=0,
                      numpy=np.__version__,python=sys.version,cpu=True)
        with (root/(part+'.done.json')).open('x') as f:
            json.dump(record,f)
        print(part,len(data['choices']),record['seconds'],flush=True)


if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
