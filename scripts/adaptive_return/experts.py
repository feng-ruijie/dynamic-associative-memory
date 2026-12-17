"""Build out-of-fold scores for training the request-dependent mixture."""
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from associative_memory import session_recall as sr
from scripts.session_return import boost
from scripts.session_return.nonlinear import forecast
from .paths import RUN, PRIOR, now, read, save, sha

BASE = dict(max_depth=4, learning_rate=.08, l2_regularization=3., min_samples_leaf=30,
            max_iter=80, early_stopping=False, random_state=414)
RETURN = dict(BASE, max_depth=3, max_iter=60, min_samples_leaf=20)


def train():
    begin = perf_counter()
    info = read(PRIOR / 'dev.features.json')
    assert sha(PRIOR/'dev.design.npz') == info['features']
    assert sha(PRIOR/'dev.evaluation.json') == info['evaluation']
    dev = read(PRIOR/'dev.evaluation.json')
    archive = read(PRIOR/'boost.json')['results']
    with np.load(PRIOR/'dev.design.npz', allow_pickle=False) as data:
        sizes = data['sizes'].astype(int)
        x = data['X'].astype(float)
    starts = np.cumsum(sizes)-sizes
    answer = np.array([r['answer'] for r in dev])
    folds = np.array([int(r['repo'], 16)//4 % 5 for r in dev])
    foldrows = np.repeat(folds, sizes)
    selected = np.zeros(len(x), int)
    selected[starts+answer] = 1
    # Conditional ranker over earlier tasks only. Never condition the gate, inference
    # rows or test selection on a switch. Every request gets every expert's score.
    older = x[:, sr.ALL.index('position')] < 1
    switched = (answer != 0) & (sizes > 2)
    eligible = older & np.repeat(switched, sizes)
    scores = {}
    for name, n in [('frequency', len(sr.CONTENT+sr.FREQUENCY)), ('dynamic', len(sr.ALL)),
                    ('return', len(sr.ALL))]:
        inputs = boost.augment(x[:, :n], sizes)
        mask = eligible if name == 'return' else np.ones(len(x), bool)
        options = RETURN if name == 'return' else BASE
        logit = np.empty(len(x))
        for f in range(5):
            train = (foldrows != f) & mask
            tree = HistGradientBoostingClassifier(**options).fit(inputs[train], selected[train])
            logit[foldrows == f] = tree.decision_function(inputs[foldrows == f])
        scores[name] = logit
        if name == 'return':
            model = HistGradientBoostingClassifier(**options).fit(inputs[mask], selected[mask])
            packed = boost.export(model)
            assert np.allclose(boost.margins(packed, inputs), model.decision_function(inputs), atol=1e-10)
            save(RUN/'return.json', packed)
            logit = np.where(older, logit, -np.inf)
        guess = forecast(logit, sizes)[0]
        if name != 'return':
            assert np.array_equal(guess, archive[name][1]['predictions'])
        print(name, int((guess == answer).sum()), int(((guess == answer) & (answer != 0)).sum()), flush=True)
    with (RUN/'oof.npz').open('xb') as out:
        np.savez_compressed(out, **scores)
    save(RUN/'experts.json', dict(done=now(), seconds=perf_counter()-begin, rows=len(dev),
         switch_training=int(switched.sum()), sklearn=sklearn.__version__, numpy=np.__version__,
         folds='int(repo,16)//4 % 5', base_options=BASE, return_options=RETURN,
         script=sha(Path(__file__)), oof=sha(RUN/'oof.npz'), specialized=sha(RUN/'return.json'),
         dev_features=info['features'], dev_labels=info['evaluation'], base_oof_guesses_match=True))


if __name__ == '__main__':
    assert __debug__
    with threadpool_limits(1):
        train()
