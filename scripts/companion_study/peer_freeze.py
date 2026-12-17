"""Use only six validation projects to trade off old and novel companions."""
from itertools import product
from time import perf_counter
from pathlib import Path
import numpy as np
from .extension import MORE
from .collect import RUN,read,sha,save,now,GROUPS
from .peer_fit import GROUPS as EXTRA
from .peers import matrix,load
from .peer_predict import arms,reserve,rank,rp
from .dev import relevance

BASE = ['direct','complete','cohort']
HEADS = [*BASE,*EXTRA]


def models():
    return {k:read((RUN if k in BASE else MORE)/(k+'.trees.json')) for k in HEADS}


def choose():
    t=perf_counter()
    x,sizes = matrix('validate')
    rows = load('validate')
    heads = models()
    scores = arms(x,sizes,heads)
    seen = np.array([bool(r['eligible']) for r in rows])
    repo = np.array([r['repo'] for r in rows])
    linked = np.array([bool(r['linked']) for r in rows])
    order = np.arange(len(x))
    positives = np.concatenate([[p in r['eligible'] for p in r['order']] for r in rows])
    def evaluate(values):
        chosen = rank(values,sizes)
        good = positives[(np.cumsum(sizes)-sizes)[:,None]+chosen].any(axis=1)
        return dict(overall=float(np.mean([good[seen&(repo==k)].mean() for k in GROUPS['validate']])),
                    novel=float(np.mean([good[seen&~linked&(repo==k)].mean() for k in GROUPS['validate']])))
    controls = {k:evaluate(v) for k,v in scores.items() if k!='unlinked'}
    options = []
    for bonus,w in product([0.,.25,.5,.75,1.,1.5,2.,3.,100.],[0.,.5,1.]):
        trial = dict(bonus=bonus,weight=w)
        options.append(dict(settings=trial,**evaluate(reserve(x,sizes,scores,**trial))))
    threshold = controls['sibling']['overall']-.003
    chosen = max([k for k in options if k['overall']>=threshold],
                  key=lambda d:(d['novel'],d['overall'],-d['settings']['bonus']))
    save(MORE/'selection.json',dict(done=now(),seconds=perf_counter()-t,checks=controls,grid=options,
        choice=chosen,script=sha(Path(__file__)),rule='Largest novel macro Hit@3 within 0.30pp of '
        'unadjusted validation sibling accuracy. Break ties by overall Hit@3 then smaller bonus.'))
    print(controls,chosen,flush=True)
    files=[MORE/'fresh.npz',MORE/'fresh.extra.npz',Path(__file__).with_name('predict.py'),
           Path(__file__).with_name('peer_predict.py'),Path(rp.__file__)]
    files.extend((RUN if k in BASE else MORE)/(k+'.trees.json') for k in HEADS)
    lock=dict(recorded=now(),models=HEADS,settings=chosen['settings'],labels=sha(MORE/'fresh.labels.gz'),
         files={p.name:sha(p) for p in files},source=sha(MORE/'acquisition.json'),
         validation=sha(MORE/'selection.json'),primary='Novel-pair macro Hit@3 when NONE of the true known '
         'companions was ever linked to the seed in the active window. Compare novel vs original complete, '
         'and structure-only. Check overall and linked-case cost as co-reported guardrails. Unknown status '
         'used only for slicing. Equal weight per project. 10000 paired project draws seed 20261215.',
         diagnostics='Sibling vs rich to isolate peer evidence without novelty bonus. Direct vs full, '
         'timeless, shuffled sibling signals, fixed slot and specialist. Report no improvement or false '
         'diversification when observed. Same candidate generation and 10 training repositories. '
         'Prior 24-project evaluation motivated this extension. No fitting on the additional 28 projects.')
    save(MORE/'novelty.lock.json',lock)
    print(sha(MORE/'novelty.lock.json'))


if __name__=='__main__':
    assert __debug__
    choose()
