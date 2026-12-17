"""Score six delivery interventions without multiplying independent sample size."""
from pathlib import Path
from time import perf_counter
import numpy as np
from associative_memory import receipt_trust as trust, return_policy as rp
from scripts.return_study.score import compare
from scripts.return_study.paths import receipt
from .sample import RUN, read, sha, now
from .evidence import load, prepare

FROZEN = 'e94d608a6a29236926568bc7bd58e3228548d4cdbac835d5f4854cc0863dfef6'


def main():
    begin = perf_counter()
    lock = read(RUN/'gates.lock.json')
    assert sha(RUN/'gates.lock.json')==FROZEN
    assert sha(RUN/'gates.json')==lock['models'] and sha(Path(trust.__file__))==lock['engine']
    assert sha(Path(__file__).with_name('evidence.py'))==lock['evidence']
    rows,x,sizes,regimes = load('field')
    policies = read(RUN/'gates.json')
    names = ['arrival','receipt',*policies]
    keep = np.asarray([r['answer']>=0 for r in rows])
    y = np.asarray([r['answer'] for r in rows])
    starts = np.cumsum(sizes)-sizes
    agree = {k:np.zeros(len(y)) for k in names}
    cost = {k:np.zeros(len(y)) for k in names}
    details = {}
    archive = {}
    for cond in regimes:
        panel = {}
        signals,p,q,a,b = prepare('field',rows,x,sizes,cond)
        current = {}
        traces = []
        for key in names:
            if key in policies:
                w = trust.weight(signals,policies[key])
            else:
                w = np.full(len(y),float(key=='receipt'))
            mass,known = trust.combine(sizes,p,q,a,b,w)
            guess,peak = rp.choose(mass,sizes)
            correct = (y==guess).astype(float)
            answers = known*peak>.8
            wrong = (answers & (y!=guess))
            loss = (~answers).astype(float)+5*wrong
            agree[key] += correct/len(regimes)
            cost[key] += loss/len(regimes)
            current[key] = correct
            nll = -np.log(np.maximum(mass[starts[keep]+y[keep]],1e-12)).mean()
            traces.append(np.column_stack([guess,w,known*peak,answers]))
            panel[key] = dict(hits=int(correct.sum()),wrong_switch=int(((y==0)&(guess!=0)).sum()),
                recovered=int(((y>0)&(guess==y)).sum()),nll=float(nll),accuracy=float(correct[keep].mean()),
                mean_receipt_weight=float(w[keep].mean()),accepted=int(answers.sum()),open_errors=int(wrong.sum()),
                unknown_accepted=int((answers & ~keep).sum()),cost=float(loss.mean()))
        archive[cond] = np.stack(traces,axis=1).astype('<f4')
        delta = {key:100.*(current['online']-current[key]) for key in names if key!='online'}
        details[cond] = dict(arms=panel,paired_gain_pp=compare(rows,delta,keep))
        print(cond,*(panel[k]['hits'] for k in names),round(panel['online']['mean_receipt_weight'],3),flush=True)
    data = RUN/'decisions.npz'
    if not data.exists():
        with data.open('xb') as f:
            np.savez_compressed(f,**archive)
    else:
        with np.load(data,allow_pickle=False) as old:
            assert all(np.array_equal(old[k],v) for k,v in archive.items())
    pooled = {k:dict(accuracy=float(agree[k][keep].mean()),cost=float(cost[k].mean())) for k in names}
    delta = {k:100*(agree['online']-agree[k]) for k in names if k!='online'}
    comparison = compare(rows,delta,keep)
    prices = compare(rows,{k:cost['online']-cost[k] for k in names if k!='online'},np.ones(len(rows),bool))
    print(len(y),int(keep.sum()),pooled,comparison)
    receipt(RUN/'results.json',dict(done=now(),seconds=perf_counter()-begin,script=sha(Path(__file__)),
         lock=FROZEN,rows=len(y),known=int(keep.sum()),switch=int((y>0).sum()),arms=names,
         layout=['choice','receipt_weight','support','answered'],output=sha(data),
         pooled=pooled,paired_pp=comparison,paired_cost=prices,conditions=details))


if __name__=='__main__':
    assert __debug__
    main()
