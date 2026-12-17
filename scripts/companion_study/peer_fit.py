"""Control additional path semantics separately from peer evidence and diversity."""
from pathlib import Path
from time import perf_counter
import numpy as np
import sys
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from associative_memory import peer_recall as pr, companion as cp, return_policy as rp
from scripts.session_return.boost import export
from .extension import MORE
from .peers import matrix,load
from .train import PARAMS,labels
from .collect import save,sha,now

START = len(cp.FIELDS)
LEX_END = START+len(pr.LEXICAL)
PEER = LEX_END+len(pr.PERSONAL)
LAST = START+len(pr.FIELDS)
GROUPS = {
    'structure':list(range(len(cp.DIRECT)))+list(range(START,LEX_END)),
    'rich':list(range(PEER)),
    'sibling':list(range(LAST)),
    'unlinked':list(range(LAST)),
    'timeless':list(range(len(cp.DIRECT)+len(cp.PAIR)))+list(range(START,LEX_END))+
            [PEER+i for i in [0,1,2,3,5,8,9,10,12,13,15,17,18]],
}


def fit(x,sizes,y,k):
    start = perf_counter()
    cols = GROUPS[k]
    keep = x[:,31]==0 if k=='unlinked' else np.ones(len(x),bool)
    design = rp.aggregate(x[:,cols].astype(float),sizes,'point')
    model = HistGradientBoostingClassifier(**PARAMS).fit(design[keep],y[keep])
    tree = export(model)
    sample = design[::97]
    assert np.allclose(rp.tree_logits(sample,tree),model.decision_function(sample),atol=1e-10)
    path = MORE/(k+'.trees.json')
    save(path,dict(columns=cols,tree=tree))
    save(MORE/(k+'.fit.json'),dict(done=now(),seconds=perf_counter()-start,name=k,
        rows=int(keep.sum()),positive=int(y[keep].sum()),params=PARAMS,weights=sha(path),
        input_extra=sha(MORE/'train.extra.json'),script=sha(Path(__file__))))
    print(k,round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    assert __debug__
    with threadpool_limits(3):
        x,sizes = matrix('train')
        y = labels(load('train'))
        assert len(x)==len(y) and x.shape[1]==LAST
        for key in sys.argv[1:]:
            fit(x,sizes,y,key)
