"""CPU-only test on anonymous feature tables; no paths or outcome IDs available."""
import json,sys
from datetime import datetime
from time import perf_counter
from pathlib import Path
import numpy as np

if __package__:
    from scripts.companion_study.predict import raw,rank,read,sha,rp
else:
    from predict import raw,rank,read,sha,rp


def score(mode,root,models,cfg):
    with np.load(root/(mode+'.npz'),allow_pickle=False) as z:
        x,n=z['X'],z['sizes'].astype(int)
    assert n.min()>=3 and n.max()<=72 and len(x)==sum(n)
    all_scores={}
    if mode=='seen':
        for k in ('direct','binary','occurrences','days','decay','decay_days','cohort','complete','sibling'):
            all_scores[k]=raw(x,n,models[k])
        for name,col in [('raw_counts',31),('raw_decay',40),('lexical',13)]:
            all_scores[name]=x[:,col].astype(float)
    else:
        for k,head in models['cold'].items():
            all_scores[k]=raw(x,n,head)
        all_scores['raw_paths']=x[:,cfg['cold_columns'].index('mass')].astype(float)
        all_scores['lexical']=x[:,cfg['cold_columns'].index('text')].astype(float)
    ranks=np.stack([rank(v,n) for v in all_scores.values()],axis=1)
    starts=(np.cumsum(n)-n)[:,None]
    scores=np.stack([v[starts+ranks[:,i,:]] for i,v in enumerate(all_scores.values())],axis=1)
    return dict(ranks=ranks,logits=scores.astype('<f4')),list(all_scores)


def run(root):
    lock=read(root/'inference.json')
    assert all(sha(root/k)==v for k,v in lock['files'].items())
    assert not (root/'source').exists() and not list(root.glob('*.gz'))
    models=read(root/'models.json')
    for mode in ('new','seen'):
        out=root/(mode+'.out.npz')
        meta=root/(mode+'.done.json')
        if meta.exists():
            assert read(meta)['out']==sha(out) and read(meta)['lock']==sha(root/'inference.json')
            continue
        start=perf_counter()
        values,methods=score(mode,root,models,lock)
        with out.open('xb') as f:
            np.savez_compressed(f,**values)
        status=dict(methods=methods,n=len(values['ranks']),seconds=perf_counter()-start,
                 done=datetime.now().astimezone().isoformat(),out=sha(out),lock=sha(root/'inference.json'),
                 api_cny=0,model_tokens=0,cpu=True,numpy=np.__version__,python=sys.version)
        with meta.open('x') as f:
            json.dump(status,f)
        print(mode,status,flush=True)


if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
