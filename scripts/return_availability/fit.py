"""Fit current-availability and history-based gates without using the fresh field cohort."""
import numpy as np
from scipy.optimize import minimize
from time import perf_counter
from pathlib import Path
from associative_memory import receipt_trust as trust
from .sample import RUN, save, sha, now
from .evidence import load, prepare, LOCKS

P = len(trust.PRESENT)
D = P+len(trust.PAST)


def solve(signals,truth,cols):
    a,b = truth.T
    x = signals[:,cols]
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0),1.e-3)
    design = np.column_stack([np.ones(len(x)),np.clip((x-mean)/scale,-4.,4.)])
    penalty = np.full(design.shape[1],20.)
    penalty[0] = .1
    def evaluate(theta):
        w = trust.rp.sigmoid(design@theta)
        y = a+(b-a)*w
        loss = -np.log(y).sum()+.5*np.sum(penalty*theta**2)
        gradient = design.T@((a-b)*w*(1.-w)/y)+penalty*theta
        return loss,gradient
    result = minimize(evaluate,np.zeros(design.shape[1]),method='L-BFGS-B',jac=True,options=dict(ftol=1.e-11))
    assert result.success
    return dict(columns=cols,mean=mean.tolist(),scale=scale.tolist(),coef=result.x[1:].tolist(),bias=result.x[0])


def main():
    started = perf_counter()
    rows,x,sizes,conditions = load('validation')
    y = np.asarray([r['answer'] for r in rows])
    starts = np.cumsum(sizes)-sizes
    records = []
    for k in conditions:
        values,p,q,_,_ = prepare('validation',rows,x,sizes,k)
        mask = y>=0
        idx = starts[mask]+y[mask]
        records.append((values[mask],np.column_stack([p[idx],q[idx]])))
    X,truth = [np.vstack(z) for z in zip(*records)]
    models = {}
    for name,cols in [('constant',[]),('history',list(range(P,D))),('present',list(range(P))),
                      ('online',list(range(D)))]:
        policy = solve(X,truth,cols)
        models[name] = policy
        print(name,len(X),round(float(trust.weight(X,policy).mean()),4))
    save(RUN/'gates.json',models)
    lock = dict(done=now(),seconds=perf_counter()-started,code=sha(Path(__file__)),models=sha(RUN/'gates.json'),
         evidence=sha(Path(__file__).with_name('evidence.py')),engine=sha(Path(trust.__file__)),inputs=LOCKS,
         names=trust.PRESENT+trust.PAST,
         policy='Fit regularized conditional log loss at equal per-request weight under five delivery '
                'variants of validation. Only accept feedback after all decisions at one timestamp. '
                'No access to actual availability regime. No updating trees or gate on field set.',
         primary='Average paired top-1 per known return over six simulated delivery channels in the '
                 'same new workspace histories, vs always using receipt-aware ranking. Bootstrap connected '
                 'components 10000 times with seed 20261215. Do not count six copies as independent.',
         controls='Online vs same mixture without history, constant blend, prior outcomes only, '
                  'arrival only, receipt only. Report each regime and support-vs-ask cost separately.')
    save(RUN/'gates.lock.json',lock)
    print(sha(RUN/'gates.lock.json'))


if __name__=='__main__':
    assert __debug__
    main()
