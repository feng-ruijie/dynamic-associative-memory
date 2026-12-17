"""Portable predictor. Only anonymous numeric arrays, code and sealed weights are required."""
from pathlib import Path
from time import perf_counter
from datetime import datetime
from hashlib import sha256
import sys,json
import numpy as np
if __package__:
    from associative_memory import return_policy as rp
else:
    import return_policy as rp


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def raw(x,sizes,pack):
    values = []
    starts = np.r_[0,np.cumsum(sizes)]
    for i in range(0,len(sizes),1100):
        batch = sizes[i:i+1100]
        region = x[starts[i]:starts[i+len(batch)],pack['columns']]
        design = rp.aggregate(region.astype(float),batch,'point')
        values.append(rp.tree_logits(design,pack['tree']))
    return np.concatenate(values)


def rank(scores,sizes,k=3):
    starts=np.cumsum(sizes)-sizes
    # Input order breaks ties by last exposure, then lexical path.
    result=np.empty((len(sizes),k),dtype='i1')
    for i,(start,n) in enumerate(zip(starts,sizes,strict=True)):
        result[i] = np.argsort(-scores[start:start+n],kind='stable')[:k]
    return result


def score(x,sizes,config,packs,*,controls):
    assert sizes.min()>=3 and sizes.max()<=127 and sum(sizes)==len(x)
    def col(name):
        return x[:,config['fields'].index(name)].astype(float)
    names,choices,confidence = [],[],[]
    def add(name,values,predicted=False):
        names.append(name)
        top = rank(values,sizes)
        choices.append(top)
        selected = (np.cumsum(sizes)-sizes)[:,None]+top
        support = rp.sigmoid(values[selected]) if predicted else np.zeros_like(top,dtype=float)
        confidence.append(support)
    for name,field in [('latest','candidate_age'),('frequency','candidate_frequency'),('lexical','text'),
                       ('count','count'),('cosine','cosine'),('decay','decay'),('day_decay','day_decay')]:
        values = col(field)
        add(name,-values if name=='latest' else values)
    add('name_then_count',col('text')+.05*np.log1p(col('count')))
    for name,pack in packs.items():
        add(name,raw(x,sizes,pack),True)
    if controls:
        # Permute candidate bindings within a roster, keeping direct signals fixed.
        rng = np.random.default_rng(72117)
        offsets = np.cumsum(sizes)-sizes
        permutation = np.concatenate([rng.permutation(n)+s for n,s in zip(sizes,offsets)])
        start = config['binding_start']
        swapped = x.copy()
        swapped[:,start:] = x[permutation,start:]
        assert np.array_equal(swapped[:,:start],x[:,:start])
        add('shuffled',raw(swapped,sizes,packs['complete']),True)
    return dict(choices=np.stack(choices,axis=1),confidence=np.stack(confidence,axis=1).astype('<f4')),names


def run(root):
    t = perf_counter()
    lock = read(root/'lock.json')
    assert not list(root.glob('*.labels.gz')) and not (root/'source').exists()
    assert all(sha(root/name)==h for name,h in lock['files'].items())
    models = {key:read(root/(key+'.trees.json')) for key in lock['models']}
    with np.load(root/'test.npz',allow_pickle=False) as z:
        x,sizes = z['X'],z['sizes'].astype(int)
    out,names = score(x,sizes,lock,models,controls=True)
    target = root/'decisions.npz'
    with target.open('xb') as f:
        np.savez_compressed(f,**out)
    result = dict(n=len(sizes),methods=names,sha256=sha(target),lock=sha(root/'lock.json'),cpu=True,
                  done=datetime.now().astimezone().isoformat(),seconds=perf_counter()-t,
                  numpy=np.__version__,python=sys.version,api_cny=0,input_tokens=0,output_tokens=0)
    with (root/'done.json').open('x') as f:
        json.dump(result,f)
    print(result,flush=True)


if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
