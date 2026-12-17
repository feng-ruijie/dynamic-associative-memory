"""Matched controls for observable session completion timing."""
from pathlib import Path
from time import perf_counter
import sys, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from associative_memory import session_context as ctx, return_receipts as rr, return_policy as rp
from scripts.session_return.boost import export
from .train import load, OPTIONS
from .paths import RUN, now, read, save, sha

ALL = ctx.COLUMNS + rr.STATUS + rr.RESPONSE
FIRST = len(ctx.COLUMNS) + len(rr.STATUS)
PAIRED = tuple(range(FIRST+11,FIRST+25))
DISRUPT = ctx.DYNAMIC + PAIRED
DIRECT = [i for i in range(len(ALL)) if i not in DISRUPT]
GROUPS = dict(timing=DIRECT, response=list(range(len(ALL))), clocks=[*ctx.STATIC,*range(len(ctx.COLUMNS),FIRST)])


def data(part):
    x,sizes,rows = load(part)
    path = RUN/(part+'.time.npz')
    assert sha(path)==read(RUN/(part+'.time.json'))['x']
    with np.load(path) as z:
        return np.column_stack([x,z['x']]),sizes,rows


def fit(name):
    begin = perf_counter()
    cols = GROUPS[name]
    x,sizes,records = data('train')
    first = len(records)
    aux,more,other = data('old_dev')
    sizes = np.r_[sizes,more]
    base = np.vstack([x[:,cols],aux[:,cols]]).astype(float)
    y = np.array([r['answer'] for r in records+other])
    eligible = np.array([r['returning'] for r in records+other])
    starts = np.cumsum(sizes)-sizes
    assert np.array_equal(eligible,y>=0)
    hit = np.zeros(len(base),int)
    hit[starts[eligible]+y[eligible]] = 1
    above = np.repeat((y>0) & (sizes>2),sizes)
    above[starts] = False
    pack = dict(columns=cols)
    summaries = {}
    for kind, jobs in [('point',[('point',np.repeat(eligible,sizes),hit),('older',above,hit)]),
                       ('switch',[('switch',eligible,y>0),('known',np.arange(len(y))<first,eligible)])]:
        design = rp.aggregate(base,sizes,kind)
        for key,mask,target in jobs:
            t = perf_counter()
            model = HistGradientBoostingClassifier(**OPTIONS).fit(design[mask],target[mask].astype(int))
            tree = export(model)
            sample = design[::max(1,len(design)//4096)]
            assert np.allclose(rp.tree_logits(sample,tree),model.decision_function(sample),atol=1e-10)
            pack[key] = tree
            summaries[key] = dict(rows=int(mask.sum()),positive=int(target[mask].sum()),seconds=perf_counter()-t)
            print(name,key,round(summaries[key]['seconds'],2),flush=True)
        del design
    out = RUN/(name+'.trees.json')
    save(out,pack)
    save(RUN/(name+'.fit.json'),dict(name=name,model=sha(out),options=OPTIONS,components=summaries,
         sources={p:sha(RUN/(p+'.time.json')) for p in ('train','old_dev')},script=sha(Path(__file__)),
         engine=sha(Path(rp.__file__)),done=now(),seconds=perf_counter()-begin))


if __name__ == '__main__':
    assert __debug__
    with threadpool_limits(3):
        for name in sys.argv[1:]:
            fit(name)
