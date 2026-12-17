"""Trajectory-level paired comparison on sealed, out-of-repository changes."""
from pathlib import Path
from time import perf_counter
from collections import defaultdict
import numpy as np
from .audit import verify,LOCK
from .collect import RUN,read,now,sha,GROUPS
from .prepare import load
from .dev import relevance
from scripts.return_study.paths import receipt


def paired(groups,delta):
    g = np.asarray(groups)
    unique = sorted(set(g))
    effects = np.asarray([delta[g==key].mean() for key in unique])
    i = np.random.default_rng(20261215).integers(0,len(effects),size=(10000,len(effects)))
    means = effects[i].mean(axis=1)
    return dict(mean=float(effects.mean()),bounds=np.percentile(means,[2.5,97.5]).tolist(),
                groups=len(effects),wins=int((effects>0).sum()),losses=int((effects<0).sum()))


def evaluate():
    t = perf_counter()
    choices, confidence, methods = verify()
    labels = load('test')
    assert sha(RUN/'test.labels.gz')==read(RUN/'lock.json')['labels']
    repos = np.array([r['repo'] for r in labels])
    assert set(repos)==set(GROUPS['test'])
    known = np.array([len(r['eligible']) for r in labels])
    total = np.array([len(r['targets']) for r in labels])
    tested = np.array([len(r['test_targets']) for r in labels])
    linked = np.array([len(r['linked']) for r in labels])
    source = np.array([r['seed_source'] for r in labels])
    candidates = np.array([len(set(r['eligible'])&set(r['order'])) for r in labels])
    count = np.array([len(r['order']) for r in labels])
    assert np.all(choices>=0) and np.all(choices<count[:,None,None])
    assert np.all(np.diff(np.sort(choices,axis=2),axis=2)>0)
    rank_hits = relevance(labels,choices)
    test_hits = relevance(labels,choices,field='test_targets')
    active = known>0
    parts = {'eligible':active,'at_least_two':known>=2,'one':known==1,'linked':linked>0,
            'new_pair':(linked==0)&active,'mixed_pair':(linked>0)&(linked<known),
            'small_changes':active&(total<=4),'large_changes':active&(total>=5),
            'all_multi':total>0,'source_to_test':source&(tested>0)}
    panels = {}
    for key,keep in parts.items():
        if not keep.any():
            continue
        group = repos[keep]
        hit = (test_hits if key=='source_to_test' else rank_hits)[keep]
        denom = (tested if key=='source_to_test' else total if key=='all_multi' else known)[keep]
        results = {}
        metrics = dict(hit1=hit[:,:,0], hit3=hit.max(axis=2),recall3=hit.sum(axis=2)/denom[:,None],
                       all3=hit.sum(axis=2)==denom[:,None])
        groups = sorted(set(group))
        for i,method in enumerate(methods):
            result = dict(hit1=int(metrics['hit1'][:,i].sum()),hit3=int(metrics['hit3'][:,i].sum()))
            for metric,arr in metrics.items():
                per = [arr[group==g,i].mean() for g in groups]
                result[metric+'_macro'] = 100*float(np.mean(per))
                result[metric+'_pooled'] = 100*float(arr[:,i].mean())
            results[method] = result
        contrasts = {}
        compare = ['direct','binary','cohort','count','decay','day_decay','matched','sequence','shuffled']
        for other in compare:
            contrasts[other] = {k:paired(group,100*(metrics[k][:,methods.index('complete')]-
                    metrics[k][:,methods.index(other)])) for k in ('hit1','hit3','recall3')}
        control = metrics['hit3'][:,methods.index('cohort')]
        contrasts['cohort_vs_direct'] = dict(hit3=paired(group,100*(control-metrics['hit3'][:,methods.index('direct')])))
        panels[key] = dict(n=len(group),repos=len(groups),scores=results,
                paired_pp=contrasts,capacity=int((candidates[keep]>0).sum()) if key!='source_to_test' else None)
        print(key,len(group),*(round(results[n]['hit3_macro'],2) for n in
                  ('lexical','count','decay','direct','binary','cohort','matched','sequence','complete')),
                  np.round(contrasts['cohort']['hit3']['bounds'],2))
    selective={}
    for method in ['direct','binary','cohort','matched','sequence','complete']:
        i = methods.index(method)
        mask = confidence[:,i,0]>.5
        yes = rank_hits[:,i,0].astype(bool)
        selective[method] = dict(n=len(mask),picks=int(mask.sum()),correct=int(yes[mask].sum()),
           wrong=int((~yes & mask).sum()),singleton_false_positive=int(((total==0)&mask).sum()),
           coverage=float(mask.mean()),precision=float(yes[mask].mean()) if mask.any() else None)
    by_repo = {}
    for repo in GROUPS['test']:
        keep = active & (repos==repo)
        by_repo[repo]=dict(n=int(keep.sum()),hits={k:int(rank_hits[keep,i].max(axis=1).sum())
                                for i,k in enumerate(methods)})
    info = dict(done=now(),seconds=perf_counter()-t,lock=LOCK,code=sha(Path(__file__)),n=len(repos),
        no_other=int((total==0).sum()),unseen_only=int(((total>0)&~active).sum()),cases=panels,
        selective=selective,by_repo=by_repo,local_remote_exact=True,remote=read(RUN/'done.json'),
        score_definition='Ordered candidate paths join local labels by integer position. Macro averages '
        'nonempty project rates. Secondary all_multi includes new destinations in denominator. '
        'Prediction of one existing candidate is optional in the selective analysis. No files edited.')
    receipt(RUN/'results.json',info)


if __name__=='__main__':
    assert __debug__
    evaluate()
