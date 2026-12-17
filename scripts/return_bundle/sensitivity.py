"""Post-hoc diagnostics. Explicitly separate steady episodes and forced routine changes."""
from pathlib import Path
from time import perf_counter
import numpy as np
from .fit import RUN,PREVIOUS,now,receipt,read,sha
from .ablate import OUT
from scripts.return_study.grade import compare as domain_ci
from scripts.return_study.score import compare as cluster_ci


def bundle():
    rows = read(RUN/'operator/scored.json')
    picks = read(OUT/'retrieved.json')
    assert all(v['key']==r['key'] for v,r in zip(rows,picks,strict=True))
    alternatives = ('joint','global_matched','joint_day_0.7','local')
    result = {}
    for title,omit in [('all',()),('without_bursts',('burst',)),('without_injected_change',
             ('burst','switch','local')),('changed_only',('stable','short','mixed','partial','exception','burst'))]:
        pairs = [(r,z) for r,z in zip(rows,picks) if r['scenario'] not in omit]
        labels = [r for r,z in pairs]
        correct = {k:[r['ids']==z['picks'][k] for r,z in pairs] for k in alternatives}
        result[title] = dict(n=len(labels),excluded=list(omit),hits={k:sum(v) for k,v in correct.items()},
                    differences={k:domain_ci(correct['local'],v,labels) for k,v in correct.items() if k!='local'})
    return result


def session():
    labels = read(PREVIOUS/'test.labels.json')
    report = read(PREVIOUS/'test.done.json')
    with np.load(PREVIOUS/'test.forecast.npz') as z:
        forecast = z['choices']
    with np.load(PREVIOUS/'test.npz') as z:
        sizes = z['sizes'].astype(int)
    with np.load(PREVIOUS/'test.time.npz') as z:
        features = z['x']
    names = report['methods']
    y = np.asarray([r['answer'] for r in labels])
    start = np.cumsum(sizes)-sizes
    # Column global_last_age is log(1+minutes), -1 if no visible receipt exists.
    from associative_memory.return_receipts import STATUS
    age = features[start,STATUS.index('global_last_age')]
    ack = forecast[:,names.index('last_completed')]
    information = np.array([r['n_terms'] for r in labels])
    methods = ('adaptive','full','last_completed','timing','direct_matched','response')
    outcomes = {k:(forecast[:,names.index(k)]==y).astype(int) for k in methods}
    result = {}
    for k,mask in dict(no_ack=age<0,ack_vs_visit=(age>=0)&(ack!=0),same_recent=(age>=0)&(ack==0),
            within_5m=(age>=0)&(age<=np.log1p(5)),after_5m=age>np.log1p(5),
            within_day=(age>=0)&(age<=np.log1p(1440)),older_than_day=age>np.log1p(1440),
            actual_short=(information>0)&(information<=10),metadata_only=information==0).items():
        mask &= y>=0
        if not mask.any():
            result[k] = dict(n=0,hits={key:0 for key in methods},paired_pp={})
            continue
        result[k] = dict(n=int(mask.sum()),hits={key:int(v[mask].sum()) for key,v in outcomes.items()},
                  paired_pp=cluster_ci(labels,{key:100*(outcomes['response']-outcomes[key])
                             for key in ('adaptive','last_completed','direct_matched')},mask))
    assert sum(result[k]['n'] for k in ('no_ack','ack_vs_visit','same_recent'))==int((y>=0).sum())
    assert sum(result[k]['n'] for k in ('no_ack','within_5m','after_5m'))==int((y>=0).sum())
    return result


def main():
    start = perf_counter()
    b = bundle()
    s = session()
    receipt(OUT/'mix.json',dict(done=now(),seconds=perf_counter()-start,script=sha(Path(__file__)),
          memory_bundle=b,sessions=s,source=[sha(OUT/'retrieved.json'),sha(PREVIOUS/'results.json')],
          note='Exploratory slices after opening both studies. Fixed predictions. The mix of synthetic '
               'workloads is designed, not observed. The latest receipt is defined solely by the visible '
               'prefix. Cluster intervals are descriptive and not multiplicity adjusted. The first partition '
               'check caught an omitted empty no-ack cell. Kept the zero count, no confidence interval.'))
    for k,v in b.items():
        print(k,v['n'],v['hits'],np.round(v['differences']['joint']['interval'],2))
    for k,v in s.items():
        print(k,v['n'],[v['hits'][h] for h in ('adaptive','last_completed','direct_matched','response')])


if __name__=='__main__':
    main()
