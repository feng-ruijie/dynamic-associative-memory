"""Validation-only selection with equal search budgets for direct and association models."""
from itertools import product
from pathlib import Path
from time import perf_counter
import numpy as np
from associative_memory import return_policy as rp
from .feedback import data, GROUPS
from .paths import RUN, save, read, now, sha


def evaluate():
    begin = perf_counter()
    x,sizes,labels = data('validation')
    y = np.array([r['answer'] for r in labels])
    starts = np.cumsum(sizes)-sizes
    valid = y>=0
    initial = read(RUN/'selection.json')
    ceiling = initial['controls']['adaptive']['wrong_switch']
    groups = {}
    for name in GROUPS:
        raw = rp.raw_predictions(x,sizes,read(RUN/(name+'.trees.json')))
        curve = []
        for power,bias,alpha in product([1.,1.25,1.5],[-1.,-.85,-.70,-.55,-.4,-.3,-.2,-.1,0.,.1,.2],[0.,.25,.5,.75,1.]):
            if not alpha and (power!=1. or bias!=0.):
                continue
            setting = dict(power=power,bias=bias,cascade=alpha)
            mass,known = rp.masses(raw,sizes,setting)
            guess,peak = rp.choose(mass,sizes)
            nll = -np.log(mass[starts[valid]+y[valid]]).mean()
            wrong = (y==0)&(guess!=0)
            corr = (y==guess)
            selected = known*peak>.8
            cost = (5*int((selected&~corr).sum())+int((~selected).sum()))/len(y)
            curve.append(dict(correct=int(corr.sum()),switch=int(((y>0)&corr).sum()),
                wrong_switch=int(wrong.sum()),cost=cost,open_answered=int(selected.sum()),
                open_errors=int((selected&~corr).sum()),nll=float(nll),settings=setting))
        mle = min(curve,key=lambda r:r['nll'])
        allowed = [k for k in curve if k['wrong_switch']<=.9*ceiling]
        best = min(allowed or curve,key=lambda r:(max(0,r['wrong_switch']-.9*ceiling),-r['correct'],r['nll']))
        groups[name] = dict(curve=curve,mle=mle,guard=best)
        print(name,'mle',mle,'guard',best,flush=True)
    save(RUN/'frontier.json',dict(done=now(),seconds=perf_counter()-begin,source=sha(RUN/'selection.json'),
         ceiling=.9*ceiling,rule='Max validation hits subject to 90% of incumbent wrong switches. '
         'Tie break by log loss. Report unguarded log-loss minimizer separately.',
         script=sha(Path(__file__)),groups=groups))


if __name__ == '__main__':
    assert __debug__
    evaluate()
