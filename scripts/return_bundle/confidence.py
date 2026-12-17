"""Learn selective predictions on the completed shift stress set, with a separate calibrator."""
from pathlib import Path
from time import perf_counter
import gzip,json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from associative_memory import binding_confidence as bc, return_policy as rp
from scripts.session_return.boost import export
from .fit import RUN,ROOT,read,sha,save,now
from .draw import OUT

DEST = RUN/'confidence'
DEST.mkdir(exist_ok=True)
MODEL = ROOT/'configs/binding-confidence.json'


def fit():
    start = perf_counter()
    lock = read(OUT/'lock.json')
    assert lock['inputs']['events.gz']==sha(OUT/'events.gz') and lock['labels']==sha(OUT/'labels.json')
    labels = {r['id']:r for r in read(OUT/'labels.json')}
    matrices,targets,calibration,keys = [],[],[],[]
    with gzip.open(OUT/'events.gz','rt') as f:
        for line in f:
            row = json.loads(line)
            seq = [dict(time=d*86400000+i,id='e'+str(i),task=t,view=v,context=c)
                   for i,(d,t,v,c) in enumerate(row['history'])]
            tasks,x,_ = bc.design(row['tasks'],seq,row['view'],row['context'])
            label = labels[row['id']]
            matrices.append(x)
            targets.append(tasks.index(label['task']) if label['task'] else -1)
            calibration.append(label['profile']%5==4)
            keys.append(row['id'])
    y = np.asarray(targets)
    sizes = np.array([len(x) for x in matrices])
    x = np.vstack(matrices)
    starts = np.cumsum(sizes)-sizes
    calib = np.asarray(calibration)
    train = ~np.repeat(calib,sizes)
    hit = np.zeros(len(x),int)
    hit[starts[y>=0]+y[y>=0]]=1
    options = dict(max_iter=75,max_depth=3,max_leaf_nodes=7,l2_regularization=5.,min_samples_leaf=45,
                   early_stopping=False,random_state=1200,learning_rate=.08)
    models = {}
    predictions = {}
    for name,n in [('count',17),('recent',49),('context',55),('complete',x.shape[1])]:
        features = rp.aggregate(x[:,:n].astype(float),sizes,'point')
        learner = HistGradientBoostingClassifier(**options).fit(features[train],hit[train])
        packed = dict(columns=list(range(n)),tree=export(learner))
        raw = bc.classify(x,sizes,packed)
        assert np.allclose(raw,learner.decision_function(features),atol=1e-10)
        top,peak = rp.choose(raw,sizes)
        platt = LogisticRegression(C=1.,random_state=1401).fit(peak[calib,None],(top==y)[calib].astype(int))
        packed.update(slope=float(platt.coef_[0][0]),bias=float(platt.intercept_[0]))
        assert packed['slope']>0
        models[name] = packed
        predictions[name] = raw.astype('<f4')
        print(name,round(packed['slope'],3),round(packed['bias'],3),flush=True)
    save(DEST/'models.json',models)
    save(MODEL,models['complete'])
    save(DEST/'dev.keys.json',keys)
    with (DEST/'dev.npz').open('xb') as out:
        np.savez_compressed(out,sizes=sizes,targets=y,calibration=calib,**predictions)
    save(DEST/'fit.json',dict(seconds=perf_counter()-start,done=now(),script=sha(Path(__file__)),
        deploy=sha(MODEL),models=sha(DEST/'models.json'),options=options,source=sha(OUT/'lock.json'),
        engine=sha(Path(bc.__file__)),calibration='profile mod 5 equals 4. Logistic model on top logit.',
        fit_rows=int((~calib).sum()),calibrate_rows=int(calib.sum()),prior_role='New development only. '
        'All 6720 shift stress rows excluded from this policy’s test. No instance identifiers used.'))


if __name__=='__main__':
    with threadpool_limits(2):
        fit()
