"""Fit only to cross-fitted development votes. Freeze before any evaluation."""
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from associative_memory import adaptive as a, session_recall as sr
from .paths import RUN, PRIOR, CONFIG, STAGE, ROOT, now, read, save, sha

GRID = (1., 5., 25., 125.)


def solve(features, truth_votes, penalty):
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-4)
    x = np.clip((features-mean)/scale, -4., 4.)
    if penalty is None:
        x[:] = 0.
    design = np.column_stack([np.ones(len(x)), x])
    ridge = np.full((design.shape[1], 1), penalty or 1.)
    ridge[0] = .1

    def cost(theta):
        w = theta.reshape(len(ridge), -1)
        mix = softmax(design @ w, axis=1)
        joint = mix*truth_votes
        prob = joint.sum(axis=1, keepdims=True)
        loss = -np.log(prob).sum() + .5*np.sum(ridge*w*w)
        grad = design.T @ (mix-joint/prob) + ridge*w
        return loss, grad.ravel()

    result = minimize(cost, np.zeros(len(ridge)*len(a.EXPERTS)), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=1500, ftol=1e-11))
    if not result.success:
        raise RuntimeError(result.message)
    fit = result.x.reshape(len(ridge), -1)
    return dict(signals=list(a.SIGNALS), experts=list(a.EXPERTS), penalty=penalty,
                mean=mean.tolist(), scale=scale.tolist(), bias=fit[0].tolist(), coef=fit[1:].tolist())


def train():
    begin = perf_counter()
    meta = read(RUN/'experts.json')
    assert sha(RUN/'oof.npz') == meta['oof']
    assert sha(RUN/'return.json') == meta['specialized']
    assert sha(PRIOR/'dev.design.npz') == meta['dev_features']
    assert sha(PRIOR/'dev.evaluation.json') == meta['dev_labels']
    rows = read(PRIOR/'dev.evaluation.json')
    with np.load(PRIOR/'dev.design.npz', allow_pickle=False) as z:
        sizes = z['sizes'].astype(int)
        x = z['X'].astype(float)
    with np.load(RUN/'oof.npz', allow_pickle=False) as oof:
        votes, features = a.components(x, sizes, sr.ALL, oof)
    starts = np.cumsum(sizes)-sizes
    answer = np.array([r['answer'] for r in rows])
    folds = np.array([int(r['repo'], 16)//4 % 5 for r in rows])
    truth = votes[starts+answer]
    curve = []
    for penalty in (None, *GRID):
        w = np.zeros_like(truth)
        for fold in range(5):
            mask = folds != fold
            fit = solve(features[mask], truth[mask], penalty)
            w[~mask] = a.weights(features[~mask], fit)
        pred = a.winners(a.combine(votes, sizes, w), starts, sizes)-starts
        nll = -np.log((truth*w).sum(axis=1)).mean()
        entry = dict(penalty=penalty, nll=float(nll), hits=int((pred == answer).sum()),
                     switch=int(((pred == answer) & (answer != 0)).sum()))
        print(entry, flush=True)
        curve.append(entry)
    selected = min(curve[1:], key=lambda r: r['nll'])['penalty']
    policies = {'fixed': solve(features, truth, None), 'adaptive': solve(features, truth, selected)}
    save(RUN/'policy.json', policies)
    heads = read(PRIOR/'heads.json')
    assert heads['dynamic'] == read(ROOT/'configs/session-return.json')['head']
    save(CONFIG, dict(schema=1, columns=list(sr.ALL), policy=policies['adaptive'],
                      frequency=heads['frequency'], older=read(RUN/'return.json')))
    save(RUN/'fit.json', dict(done=now(), seconds=perf_counter()-begin, curve=curve,
         selected=selected, objective='Lowest development rolling log loss, grouped by repository. '
         'Development tuning diagnostics only: out-of-fold experts reused across gate folds.',
         scipy=scipy.__version__, deployment=sha(CONFIG), script=sha(Path(__file__))))
    lock = dict(registered=now(), columns=list(sr.ALL), boundary=len(sr.CONTENT+sr.FREQUENCY),
        primary='New reserve: rolling top-1, adaptive minus frozen legacy dynamic. '
                '95% paired repository cluster percentile interval (10000 resamples, seed 20261215).',
        controls='Constant weights trained on identical votes, latest, lexical best, frequency, '
                 'old-only, shuffled associations with unaltered direct inputs.',
        secondary='Actor clusters, last per workspace, switch vs stay, <=10 terms, day/week gap, '
                  'no exact match. Prior 42186 entirely regression. No post-score adjustment.',
        hashes={'heads.json': sha(PRIOR/'heads.json'), 'policy.json': sha(RUN/'policy.json'),
                'return.json': sha(RUN/'return.json'), 'adaptive.py': sha(Path(a.__file__)),
                'predict.py': sha(Path(__file__).with_name('predict.py'))},
        inputs={key: {f: sha(d/f) for f in ('hold.design.npz', 'hold.evaluation.json')}
                for key, d in [('regression', PRIOR), ('reserve', STAGE)]})
    save(RUN/'locked.json', lock)


if __name__ == '__main__':
    assert __debug__
    with threadpool_limits(1):
        train()
