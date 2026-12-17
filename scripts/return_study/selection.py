"""Choose mixing and a conservative switch frontier on validation workspaces only."""
from itertools import product
from pathlib import Path
from time import perf_counter
import numpy as np

from associative_memory import adaptive, adaptive_session, session_context as ctx, return_policy as rp
from .train import load
from .paths import RUN, read, save, now, sha


def calculate():
    begin = perf_counter()
    x,sizes,labels = load('validation')
    ok = np.array([r['returning'] for r in labels])
    y = np.array([r['answer'] for r in labels])
    start = np.cumsum(sizes)-sizes
    latest = (y==0) & ok
    change = (y>0) & ok
    baseline = adaptive_session.AdaptiveSessionRouter()
    mass,w,votes = adaptive.predict(x[:,:35],sizes,ctx.sr.ALL,baseline.forests,baseline.policy)
    results = {}
    curves = {}
    best = {}
    def score(p):
        guess,peak = rp.choose(p,sizes)
        assert np.allclose(np.add.reduceat(p,start),1.)
        loss = -np.log(np.maximum(p[start[ok]+y[ok]],1e-12))
        corr = guess==y
        return dict(correct=int((ok & corr).sum()),switch=int((change & corr).sum()),
                    wrong_switch=int((latest & ~corr).sum()),nll=float(loss.mean()))
    for k,v in [('adaptive',mass),('dynamic',votes[:,3]),('frequency',votes[:,2])]:
        results[k] = score(v)
    for group in ('previous','ablate','static','full'):
        model = read(RUN/(group+'.trees.json'))
        raw = rp.raw_predictions(x,sizes,model)
        initial = dict(power=1.,bias=0.,cascade=0.)
        results[group] = score(rp.masses(raw,sizes,initial)[0])
        if 'known' not in raw:
            continue
        curve = []
        for power,bias,alpha in product([.8,1.,1.25,1.5],[-.6,-.35,-.2,-.1,0.,.1,.2],[.25,.5,.75,1.]):
            params = dict(power=power,bias=bias,cascade=alpha)
            values, _ = rp.masses(raw,sizes,params)
            curve.append(dict(**score(values),settings=params))
        curve.append(dict(**results[group],settings=initial))
        curves[group] = curve
        mle = min(curve,key=lambda k:k['nll'])
        # Default operating point follows log loss, with a separate control
        # maximizing recoveries under the incumbent's false-switch budget.
        budget = results['adaptive']['wrong_switch']
        allowed = [r for r in curve if r['wrong_switch']<=budget]
        guard = min(allowed or curve,key=lambda r:(max(0,r['wrong_switch']-budget),-r['correct'],r['nll']))
        best[group] = dict(mle=mle,guard=guard)
    receipt = dict(done=now(),seconds=perf_counter()-begin,script=sha(Path(__file__)),rows=len(y),
                   eligible=int(ok.sum()),switches=int(change.sum()),inputs=sha(RUN/'validation.meta.json'),
                   controls=results, selected=best, curves=curves)
    save(RUN/'selection.json',receipt)
    print(receipt['eligible'],receipt['switches'])
    print(results)
    print(best)


if __name__ == '__main__':
    assert __debug__
    calculate()
