"""Retrospective audit of the most recent visit whose completion was visible."""
from pathlib import Path
from time import perf_counter
import numpy as np
from associative_memory.return_receipts import STATUS
from associative_memory.return_policy import choose
from .ablate import OUT
from .fit import PREVIOUS, receipt, read, sha, now
from scripts.return_study.score import compare


def main():
    begin = perf_counter()
    base = PREVIOUS
    spec = read(base/'context.lock.json')
    paths = [base/k for k in ['test.npz','test.time.npz','test.labels.json','test.forecast.npz']]
    assert sha(paths[0])==spec['files']['test.npz'] and sha(paths[1])==spec['files']['test.time.npz']
    assert sha(paths[2])==spec['labels']['test']
    meta = read(base/'test.done.json')
    assert sha(paths[3])==meta['output']
    labels = read(paths[2])
    with np.load(paths[0]) as z:
        sizes = z['sizes'].astype(int)
    starts = np.cumsum(sizes)-sizes
    with np.load(paths[1]) as z:
        t = z['x']
    with np.load(paths[3]) as z:
        votes = z['votes']
        prior = z['choices']
    y = np.asarray([r['answer'] for r in labels])
    keep = y>=0
    methods = meta['methods']
    has_end = t[:,STATUS.index('latest_pending')]==0
    available = np.add.reduceat(has_end.astype(int),starts)
    assert np.array_equal(y[keep]>=0,np.ones(int(keep.sum()),bool))
    truth = starts[keep]+y[keep]
    old_mask = t[:,STATUS.index('ack')]>0
    output = {}
    # If no visible confirmation, retain the original prediction. Never use
    # this retrospective filter in deployment: delayed or missing receipts can exclude truth.
    for mode,cap in [('last_done',has_end),('ever_done',old_mask)]:
        nonempty = np.add.reduceat(cap.astype(int),starts)>0
        for key in ('latest','adaptive','full','response','direct_matched'):
            values = votes[:,methods.index(key)].copy()
            values[~cap]=-1.
            choice,_ = choose(values,sizes)
            output[mode+'_'+key] = np.where(nonempty,choice,prior[:,methods.index(key)])
    path = OUT/'eligibility.npz'
    if not path.exists():
        with path.open('xb') as f:
            np.savez_compressed(f,**output)
    else:
        with np.load(path) as z:
            assert all(np.array_equal(z[k],v) for k,v in output.items())
    selected = (prior[:,methods.index('response')]==y).astype(int)
    table = {}
    for name,subset in [('all',keep),('at_least_two',keep&(available>=2)),
                        ('newest_not_done',keep&~has_end[starts]),('newest_done',keep&has_end[starts])]:
        correct = {k:(v==y).astype(int) for k,v in output.items()}
        cc = {k:100*(selected-v) for k,v in correct.items() if k in ('last_done_latest','last_done_adaptive')}
        table[name] = dict(n=int(subset.sum()),response=int(selected[subset].sum()),
                           hits={k:int(v[subset].sum()) for k,v in correct.items()},paired_pp=compare(labels,cc,subset))
        print(name,int(subset.sum()),int(selected[subset].sum()),table[name]['hits']['last_done_latest'])
    receipt(OUT/'eligibility.json',dict(seconds=perf_counter()-begin,done=now(),script=sha(Path(__file__)),
             included=int(keep.sum()),target_latest_completed=int(has_end[truth].sum()),
             target_has_any_completion=int(old_mask[truth].sum()),only_one=int(((available==1)&keep).sum()),
             no_ack_any_task=int((t[starts,STATUS.index('global_last_age')]<0).sum()),
             groups=table,output=sha(path),source=sha(base/'results.json'),api_cny=0,token_in=0,token_out=0,
             note='Exploratory. Completion of the preceding visit is nearly universal among true continuations. '
                  'No causal platform rule assumed. Use only receipts earlier than the query. '
                  'Not a candidate filter for clients with missing or delayed acknowledgements.'))


if __name__=='__main__':
    main()
