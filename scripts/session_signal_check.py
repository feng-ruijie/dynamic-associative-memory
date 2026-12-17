"""Remove coherent bindings from subsets of already frozen dynamic features.
These are post-hoc diagnostics, not additional independent tests or fitted arms.
"""
from datetime import datetime
from pathlib import Path
from time import perf_counter
import numpy as np
from .session_return.corpus import read,save,sha,RUN,ROOT,now
from .session_return.nonlinear import predict
from .session_return.report import DEST
from associative_memory.session_recall import ALL, BINDING


def main():
    start=perf_counter()
    locked=read(RUN/'locked.json')
    assert all(sha(RUN/p)==h for p,h in locked['hashes'].items() if not p.endswith('.py'))
    data=np.load(RUN/'hold.design.npz',allow_pickle=False)
    labels=read(RUN/'hold.evaluation.json')
    y=np.array([r['answer'] for r in labels])
    frozen=np.load(RUN/'predictions.npy',allow_pickle=False)
    idx=read(RUN/'done.json')['agents']
    assert sha(RUN/'predictions.npy')==read(RUN/'done.json')['predictions']
    coef=read(RUN/'heads.json')['dynamic']
    n=data['sizes'].astype(int)
    cast=data['permuted']
    family={
        'channel':('cue_mass','cue_lift','cue_fraction','cue_decay','view_lift'),
        'language':('walk','word_support','token_pairs'),
        'switch':('follow','resume','repeat_cue','alternation','same_as_last'),
        'cadence':('relative_interval','continuity')}
    assert set(sum(family.values(),()))==set(BINDING)
    masks={'primary':np.array([r['terminal'] for r in labels]),'all':np.ones(len(y),bool),
            'short':np.array([r['n_terms']<=10 for r in labels]),'switch':y!=0,
            'unseen':np.array([r['no_exact'] for r in labels])}
    details={}
    for name,group in dict(intact=(),**family,all=BINDING).items():
        matrix=data['X'].copy()
        for field in group:
            matrix[:,ALL.index(field)]=cast[:,BINDING.index(field)]
        guessed,_=predict(matrix,n,coef)
        if name in ('intact','all'):
            assert np.array_equal(guessed,frozen[:,idx.index('dynamic' if name=='intact' else 'shuffled')])
        scores={}
        for k,subset in masks.items():
            base=frozen[subset,idx.index('dynamic')]==y[subset]
            altered=guessed[subset]==y[subset]
            scores[k]=dict(n=int(subset.sum()),intact_correct=int(base.sum()),after=int(altered.sum()),
                           accuracy_loss_points=float(100*(base.mean()-altered.mean())))
        details[name]=scores
        print(name,[round(v['accuracy_loss_points'],3) for v in scores.values()],flush=True)
    out=ROOT/'benchmarks/reproduction/experiments/session-cue-sensitivity-20261215.json'
    summary=dict(status='post-hoc within-prefix permutation sensitivity only',time=now(),
          design='One family at a time, replace the specified dynamic inputs by the same within-history '
                 'permutation as the original control. Direct similarities, times and counts unaltered. '
                 'Dependent features can interact; changes are not additive or independent causal effects.',
          groups={k:list(v) for k,v in family.items()},results=details,script=sha(Path(__file__)),elapsed=perf_counter()-start,
          api_cny=0,model_calls=0,gen_input_tokens=0,gen_output_tokens=0,training_calls=0,
          artifacts={DEST.relative_to(ROOT).as_posix():sha(DEST)})
    if out.exists():
        for k in ('time','elapsed'):
            summary[k]=read(out)[k]
    save(out,summary)
    print(sha(out))


if __name__=='__main__':
    main()
