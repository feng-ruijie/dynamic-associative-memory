"""Fit comparable classifiers on ten development repositories only."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import sklearn
from associative_memory import return_policy as rp, companion as cp
from scripts.session_return.boost import export
from .prepare import load
from .collect import RUN,save,read,sha,now

n = len(cp.DIRECT)
b = n+len(cp.PAIR)
end = b+len(cp.ORDER)
MODELS = dict(direct=list(range(n)),cohort=list(range(b)),binary=[*range(n),cp.FIELDS.index('association')],
          matched=[*range(b),40,41,42,43],sequence=list(range(end)),complete=list(range(len(cp.FIELDS))))
PARAMS = dict(max_iter=96,max_depth=4,max_leaf_nodes=15,min_samples_leaf=45,learning_rate=.08,
              l2_regularization=4.,random_state=5431,early_stopping=False)


def matrix(part):
    p=RUN/(part+'.npz')
    assert read(RUN/(part+'.design.json'))['matrix']==sha(p)
    with np.load(p,allow_pickle=False) as stream:
        return stream['X'],stream['sizes'].astype(int)


def labels(rows):
    output = []
    for r in rows:
        keep = set(r['eligible'])
        output.extend(int(k in keep) for k in r['order'])
    return np.asarray(output,dtype='i1')


def train(name,x,sizes,y):
    t = perf_counter()
    cols = MODELS[name]
    design = rp.aggregate(x[:,cols].astype(float),sizes,'point')
    model = HistGradientBoostingClassifier(**PARAMS).fit(design,y)
    tree = export(model)
    sample = design[::79]
    assert np.allclose(rp.tree_logits(sample,tree),model.decision_function(sample),atol=1e-10)
    path = RUN/(name+'.trees.json')
    save(path,dict(columns=cols,tree=tree))
    save(RUN/(name+'.training.json'),dict(done=now(),seconds=perf_counter()-t,model=name,
        shape=design.shape,positive=int(y.sum()),params=PARAMS,output=sha(path),
        source=sha(RUN/'train.design.json'),code=sha(Path(__file__)),sklearn=sklearn.__version__))
    print(name,round(perf_counter()-t,2),flush=True)


if __name__=='__main__':
    assert __debug__
    rows = load('train')
    values,sizes = matrix('train')
    y = labels(rows)
    assert len(y)==len(values)
    with threadpool_limits(3):
        for key in sys.argv[1:]:
            train(key,values,sizes,y)
