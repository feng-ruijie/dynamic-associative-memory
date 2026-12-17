"""Secondary isolated counts on the two earlier seen-anchor cohorts."""
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingClassifier
from .train import matrix,load,labels,PARAMS,export,rp,MODELS
from .collect import ROOT,RUN,sha,now,save,read
from .extension import MORE
from associative_memory import companion as cp

OUT=ROOT/'runs/companion-strength-20261215'
OUT.mkdir(exist_ok=True)
TREATMENTS = dict(occurrences='count',days='days',decay='decay',decay_days='day_decay')
PREVIOUS=('binary','cohort','complete')


def fit():
    start=perf_counter()
    x,sizes=matrix('train')
    y=labels(load('train'))
    info={}
    files=[Path(__file__).with_name('strength_run.py'),Path(__file__).with_name('predict.py'),
        Path(rp.__file__),RUN/'test.npz',MORE/'fresh.npz']
    for part,signal in TREATMENTS.items():
        t=perf_counter()
        cols=MODELS['binary']+[cp.FIELDS.index(signal)]
        pack=OUT/(part+'.trees.json')
        values=rp.aggregate(x[:,cols].astype(float),sizes,'point')
        clf=HistGradientBoostingClassifier(**PARAMS).fit(values,y)
        tree=export(clf)
        sample=values[::307]
        assert np.allclose(rp.tree_logits(sample,tree),clf.decision_function(sample),atol=1e-10)
        save(pack,dict(columns=cols,tree=tree))
        files.append(pack)
        info[part]=dict(signal=signal,elapsed=perf_counter()-t,columns=cols)
        print(part,round(info[part]['elapsed'],2),flush=True)
    for key in PREVIOUS:
        f=RUN/(key+'.trees.json')
        assert sha(f)==read(RUN/(key+'.training.json'))['output']
        files.append(f)
    config=dict(done=now(),seconds=perf_counter()-start,n=len(y),treatments=info,
        methods=list(PREVIOUS)+list(TREATMENTS),options=PARAMS,files={p.name:sha(p) for p in files},
        training=sha(RUN/'train.design.json'),code=sha(Path(__file__)),
        role='Post-hoc same-cohort check. Same ten training projects, same candidates, same capacity. '
        'Compare the ever-linked indicator vs adding exactly one pair-strength variable. '
        'Secondary temporal contrast: add exponential time weighting instead of raw count. '
        'Report all 52 repositories in the first and second scored groups. Prior labels have been opened. '
        'Use paired repository bootstrap with 10000 replicates; no hyperparameter selection. '
        'As a placebo rotate only positive counts among already-linked candidates in each roster. '
        'The event-level candidate set and whether an edge exists do not change.')
    save(OUT/'strength.lock.json',config)
    print(sha(OUT/'strength.lock.json'))


if __name__=='__main__':
    assert __debug__
    with threadpool_limits(3):
        fit()
