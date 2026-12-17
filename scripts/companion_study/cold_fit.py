"""Hold all training cases, capacities and candidate budgets fixed."""
from pathlib import Path
from time import perf_counter
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import numpy as np
from .cold import tr,arrays,load,SETS,OUT,read,save,sha,now
from .train import PARAMS,labels,export,rp
from .predict import raw,rank
from .dev import relevance

MODELS = {'static':tr.STATIC_N,'siblings':tr.FOLDER_N,'transfer':len(tr.LABELS)}


def main():
    t=perf_counter()
    x,sizes=arrays('train')
    rows=load('train')
    gold=labels(rows)
    check,n=arrays('validate')
    targets=load('validate')
    mask=np.array([bool(r['eligible']) for r in targets])
    modules={}
    stats={}
    for key,width in MODELS.items():
        start=perf_counter()
        features=rp.aggregate(x[:,:width].astype(float),sizes,'point')
        clf=HistGradientBoostingClassifier(**PARAMS).fit(features,gold)
        pack=dict(columns=list(range(width)),tree=export(clf))
        assert np.allclose(clf.decision_function(features[::97]),rp.tree_logits(features[::97],pack['tree']))
        modules[key]=pack
        scores=raw(check,n,pack)
        predict=rank(scores,n)
        hits=relevance(targets,predict[:,None,:])[mask,0].any(1)
        stats[key]=dict(dev_n=int(mask.sum()),dev_hits=int(hits.sum()),seconds=perf_counter()-start)
        print(key,stats[key],flush=True)
        del features
    save(OUT/'heads.json',modules)
    save(OUT/'train.json',dict(done=now(),seconds=perf_counter()-t,rows=len(rows),labels=int(gold.sum()),
        options=PARAMS,controls=stats,code=sha(Path(__file__)),output=sha(OUT/'heads.json')))
    files=[OUT/'heads.json',OUT/'unseen.npz',Path(rp.__file__),Path(__file__).with_name('predict.py'),
           Path(__file__).with_name('cold_predict.py')]
    lock = dict(time=now(),files={p.name:sha(p) for p in files},names=tr.LABELS,start=tr.STATIC_N,
        second=tr.FOLDER_N,labels=sha(OUT/'unseen.cold.gz'),test=SETS['unseen'],train=SETS['train'],
        validate=SETS['validate'],condition='Trigger must be an added file outside the active prefix. One seed '
             'per eligible commit. Never used as an anchor in any of the earlier 24 or 28 scored projects. '
             'First 200 commits warm up the workspace. Prior 512 commits form active history, limit 30 per step.',
        primary='Equal-weight per-repository Hit@3 for an existing partner, transfer vs same supervised '
                'static reranker over the same expanded list. Also compare folders alone. 10000 paired '
                'project draws, seed 20261215. This is a new-file proxy, not a human preference benchmark.',
        discovery='At equal 72-path budget compare simple (name, popular, recent) vs neighbor-expanded recall '
                  'before ranking. Report coverage of any prior companion, as well as true vs permuted evidence.',
        secondary='Hit@1, hit@3, recall@3, paths in known and unseen directories, open no-partner acceptance. '
                  'Static control in this test also sees the expanded candidate pool.')
    save(OUT/'cold.lock.json',lock)
    print(sha(OUT/'cold.lock.json'))


if __name__=='__main__':
    assert __debug__
    with threadpool_limits(3):
        main()
