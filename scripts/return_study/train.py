"""Supervised development on isolated histories. No test or validation rows enter fitting."""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import sklearn
from threadpoolctl import threadpool_limits
from associative_memory import session_context as ctx, return_policy as rp
from scripts.session_return.boost import export
from .paths import RUN, now, save, read, sha

OPTIONS = dict(max_depth=4,max_leaf_nodes=15,min_samples_leaf=35,l2_regularization=4.,
               learning_rate=.08,max_iter=100,early_stopping=False,random_state=2215)
GROUPS = dict(static=list(ctx.STATIC), full=list(range(len(ctx.COLUMNS))),
              previous=list(range(len(ctx.sr.ALL))), ablate=list(ctx.STATIC)+list(range(20,35)))


def load(part):
    meta = read(RUN/(part+'.meta.json'))
    assert meta['x']==sha(RUN/(part+'.npz')) and meta['y']==sha(RUN/(part+'.labels.json'))
    with np.load(RUN/(part+'.npz'),allow_pickle=False) as data:
        x,sizes = data['x'], data['sizes'].astype(int)
    return x,sizes,read(RUN/(part+'.labels.json'))


def fit(name):
    start = perf_counter()
    out = RUN/(name+'.trees.json')
    if out.exists():
        assert sha(out) == read(RUN/(name+'.fit.json'))['model']
        return
    x,sizes,records = load('train')
    all_sizes = sizes.copy()
    aux,more,other = load('old_dev')
    cols = GROUPS[name]
    base = np.vstack([x[:,cols],aux[:,cols]]).astype(float)
    sizes = np.r_[sizes,more]
    answer = np.asarray([r['answer'] for r in records+other])
    eligible = np.asarray([r['returning'] for r in records+other])
    switched = eligible & (answer>0)
    starts = np.cumsum(sizes)-sizes
    y = np.zeros(len(base),int)
    y[starts[eligible]+answer[eligible]]=1
    mask = np.repeat(switched & (sizes>2), sizes)
    mask[starts] = False
    pack = dict(columns=cols)
    summaries = {}
    for kind in ('point','switch'):
        design = rp.aggregate(base,sizes,kind)
        for key in (('point','older') if kind=='point' else ('switch','known')):
            if name in ('previous','ablate') and key!='point':
                continue
            t = perf_counter()
            if key=='known':
                keep = np.arange(len(sizes)) < len(all_sizes)
                target = answer>=0
            elif key=='switch':
                keep = eligible
                target = switched
            else:
                keep = np.repeat(eligible,sizes) if key=='point' else mask
                target = y
            model = HistGradientBoostingClassifier(**OPTIONS).fit(design[keep],target[keep].astype(int))
            tree = export(model)
            sample = design[::max(1,len(design)//4096)]
            assert np.allclose(rp.tree_logits(sample,tree),model.decision_function(sample),atol=1e-10)
            pack[key]=tree
            summaries[key]=dict(rows=int(keep.sum()),positive=int(target[keep].sum()),seconds=perf_counter()-t)
            print(name,key,summaries[key],flush=True)
        del design
    save(out,pack)
    save(RUN/(name+'.fit.json'),dict(name=name,model=sha(out),typed=OPTIONS,components=summaries,
         sources={p:sha(RUN/(p+'.meta.json')) for p in ('train','old_dev')},script=sha(Path(__file__)),
         engine=sha(Path(rp.__file__)),done=now(),seconds=perf_counter()-start,
         sklearn=sklearn.__version__,numpy=np.__version__))


if __name__ == '__main__':
    assert __debug__
    with threadpool_limits(3):
        for part in sys.argv[1:]:
            fit(part)
