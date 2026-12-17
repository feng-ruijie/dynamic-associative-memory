"""Reserve a candidate opportunity when pooled evidence supports a previously unseen pairing."""
import numpy as np
from pathlib import Path
from time import perf_counter
from datetime import datetime
import json,sys
if __package__:
    from .predict import rank,raw,read,sha,rp
else:
    from predict import rank,raw,read,sha,rp


def arms(x,sizes,packs,*,shuffle=False):
    scores = {k:raw(x,sizes,pack) for k,pack in packs.items()}
    if shuffle:
        start = 82
        assert len(packs['rich']['columns'])==start
        order = np.concatenate([j+np.random.default_rng(4513+int(j)).permutation(n)
                                for j,n in zip(np.cumsum(sizes)-sizes,sizes)])
        modified = x.copy()
        modified[:,start:] = x[order,start:]
        scores['shuffle_peers'] = raw(modified,sizes,packs['sibling'])
    return scores


def reserve(x,sizes,scores,*,bonus,weight):
    linked = x[:,31]>0
    fused = scores['sibling'].copy()
    unlinked = scores['unlinked']
    fused[~linked] = (1.-weight)*fused[~linked]+weight*unlinked[~linked]
    # Prefer at most one novel candidate with the extra bonus, not the whole unlinked pool.
    if bonus>0:
        masked = np.where(linked,-np.inf,fused)
        starts = np.cumsum(sizes)-sizes
        top,peak = rp.choose(masked,sizes)
        can = np.isfinite(peak)
        fused[(starts+top)[can]] += bonus
    return fused


def compute(x,sizes,packs,settings):
    scores = arms(x,sizes,packs,shuffle=True)
    scores['novel'] = reserve(x,sizes,scores,**settings)
    scores['fixed_slot'] = reserve(x,sizes,scores,bonus=100.,weight=1.)
    scores['specialist'] = reserve(x,sizes,scores,bonus=0.,weight=1.)
    del scores['unlinked']
    chosen = {k:rank(values,sizes) for k,values in scores.items()}
    # Keep the full score arrays for post-hoc, offline sensitivity checks.
    return dict(choices=np.stack(list(chosen.values()),axis=1),
                scores=np.column_stack(list(scores.values())).astype('<f4')),list(chosen)


def run(root):
    t = perf_counter()
    assert not list(root.glob('*.labels.gz')) and not (root/'source').exists()
    config=read(root/'novelty.lock.json')
    assert all(sha(root/k)==v for k,v in config['files'].items())
    models={key:read(root/(key+'.trees.json')) for key in config['models']}
    with np.load(root/'fresh.npz') as xy, np.load(root/'fresh.extra.npz') as z:
        x,sizes = np.column_stack([xy['X'],z['X']]),xy['sizes'].astype(int)
    result,names=compute(x,sizes,models,config['settings'])
    out=root/'out.npz'
    with out.open('xb') as f:
        np.savez_compressed(f,**result)
    record = dict(lock=sha(root/'novelty.lock.json'),n=len(sizes),output=sha(out),
                  names=names,done=datetime.now().astimezone().isoformat(),seconds=perf_counter()-t,
                  device='cpu',api_cny=0,input_tokens=0,output_tokens=0,python=sys.version,numpy=np.__version__)
    with (root/'done.json').open('x') as f:
        json.dump(record,f)
    print(record,flush=True)


if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
