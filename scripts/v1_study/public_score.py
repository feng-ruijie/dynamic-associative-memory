"""Confirm previously specified effects at the repository rather than change level."""
from pathlib import Path
from time import perf_counter
import json,sys
import numpy as np
from .common import now,read,sha,save,receipt
from .public_data import OUT,REPOS
from .public_run import score
from .public_build import load_cases
from scripts.companion_study.stress import code

LOCK='51a30a05b12ec5e486de7bdad2230caba5e2f16ad37adf899d65d065e7dda4e5'


def local():
    spec=read(OUT/'inference.json')
    assert sha(OUT/'inference.json')==LOCK
    models=read(OUT/'models.json')
    for mode in ('new','seen'):
        t=perf_counter()
        assert sha(OUT/(mode+'.npz'))==spec['files'][mode+'.npz']
        values,names=score(mode,OUT,models,spec)
        f=OUT/(mode+'.local.npz')
        with f.open('xb') as stream:
            np.savez_compressed(stream,**values)
        save(OUT/(mode+'.local.json'),dict(lock=LOCK,output=sha(f),methods=names,
             done=now(),seconds=perf_counter()-t,script=sha(Path(__file__))))
        print('local',mode,len(values['ranks']),perf_counter()-t,flush=True)


def validate(mode):
    a,b=OUT/(mode+'.local.npz'),OUT/(mode+'.out.npz')
    here=read(OUT/(mode+'.local.json'))
    there=read(OUT/(mode+'.done.json'))
    assert sha(OUT/'inference.json')==LOCK==here['lock']==there['lock']
    assert sha(a)==here['output'] and sha(b)==there['out']
    assert here['methods']==there['methods'] and here['script']==sha(Path(__file__))
    with np.load(a) as one,np.load(b) as two:
        assert all(np.array_equal(one[k],two[k]) for k in ('ranks','logits'))
        return two['ranks'],two['logits'],here['methods']


def paired(group,values):
    unit=np.array([values[group==r].mean() for r in sorted(set(group))])
    rng=np.random.default_rng(20261215)
    simulations=unit[rng.integers(len(unit),size=(10000,len(unit)))].mean(axis=1)
    return dict(gain=float(unit.mean()),interval95=np.percentile(simulations,[2.5,97.5]).tolist(),
                interval975=np.percentile(simulations,[1.25,98.75]).tolist(),
                positive=int((unit>0).sum()),negative=int((unit<0).sum()),ties=int((unit==0).sum()),
                more=int((values>0).sum()),fewer=int((values<0).sum()))


def evaluate(mode):
    ranks,logits,names=validate(mode)
    rows=list(load_cases(mode))
    assert len(rows)==len(ranks)
    n=len(rows)
    groups=np.array([item['repo'] for item in rows])
    count=np.array([len(r['eligible']) for r in rows])
    total=np.array([len(r['targets' if mode=='seen' else 'all_targets']) for r in rows])
    eligible=count>0
    source=np.array([code(r['seed']) for r in rows])
    any_code=np.array([any(map(code,r['eligible'])) for r in rows])
    pool=np.array([len(set(r['eligible'])&set(r['order'])) for r in rows])
    x=np.zeros((n,len(names),3),dtype='i1')
    impl=np.zeros_like(x)
    for i,(r,indexes) in enumerate(zip(rows,ranks,strict=True)):
        exists=set(r['eligible'])
        candidates=r['order']
        assert r['seed'] not in candidates and indexes.min()>=0 and indexes.max()<len(candidates)
        present=np.asarray([p in exists for p in candidates])
        x[i]=present[indexes]
        impl[i]=np.asarray([p in exists and code(p) for p in candidates])[indexes]
    slices=dict(eligible=eligible,one=count==1,multiple=count>1,small=eligible&(total<=4),
                including_new=total>0,code_cue=eligible&source,code_only=source&any_code)
    if mode=='seen':
        linked=np.array([bool(r['linked']) for r in rows])
        slices.update(unlinked=eligible&~linked,linked=eligible&linked)
        comparisons=[('occurrences','binary'),('days','binary'),('decay','occurrences'),
            ('complete','cohort'),('sibling','complete'),('sibling','direct'),('complete','direct')]
    else:
        outside=np.array([r['first_in_folder'] for r in rows])
        slices.update(new_folder=outside&eligible,old_folder=~outside&eligible)
        comparisons=[('transfer','static'),('transfer','siblings'),('siblings','static')]
    panels={}
    for part,keep in slices.items():
        if not keep.any():
            continue
        valid=(impl if part=='code_only' else x)[keep]
        if part=='code_only':
            denom=np.array([sum(map(code,r['eligible'])) for r in rows])[keep]
        else:
            denom=(total if part=='including_new' else count)[keep]
        g=groups[keep]
        stats={}
        for metric,sample in dict(hit1=valid[:,:,0],hit3=valid.max(axis=2),recall3=valid.sum(axis=2)/denom[:,None],
                                  full=valid.sum(axis=2)==denom[:,None]).items():
            aggregate={k:dict(macro=100*float(np.mean([sample[g==h,i].mean() for h in sorted(set(g))])),
                           pooled=100*float(sample[:,i].mean()),sum=float(sample[:,i].sum()))
                       for i,k in enumerate(names)}
            diffs={a+'-'+b:paired(g,100.*(sample[:,names.index(a)].astype(float)-sample[:,names.index(b)]))
                   for a,b in comparisons}
            stats[metric]=dict(scores=aggregate,differences=diffs)
        panels[part]=dict(n=int(keep.sum()),projects=len(set(g)),metrics=stats)
    by_project={}
    for r in REPOS:
        m=(groups==r)&eligible
        by_project[r]=dict(n=int(m.sum()),hits={name:int(x[m,j].max(axis=1).sum()) for j,name in enumerate(names)})
    select={}
    for name in (('sibling','complete','binary') if mode=='seen' else ('static','transfer')):
        i=names.index(name)
        proposed=logits[:,i,0]>0
        select[name]=dict(n=n,shown=int(proposed.sum()),correct=int(x[proposed,i,0].sum()),
                 no_companion_but_shown=int((proposed&~eligible).sum()))
    result=dict(n=n,eligible=int(eligible.sum()),singletons=int((total==0).sum()),
                only_unseen=int(((total>0)&~eligible).sum()),reachable=int((pool>0).sum()),
                panels=panels,projects=by_project,selective=select)
    if mode=='new':
        base=np.array([len(set(r['eligible'])&set(r['baseline'])) for r in rows])
        result['expansion']=dict(coverage_before=int((base>0).sum()),coverage_after=int((pool>0).sum()),
              paired=paired(groups[eligible],100.*((pool[eligible]>0).astype(int)-(base[eligible]>0).astype(int))))
    return result


def run():
    t=perf_counter()
    assert (OUT/'infer.exit').read_text().strip()=='0'
    results={k:evaluate(k) for k in ('seen','new')}
    for mode,record in results.items():
        summary=record['panels']['eligible']['metrics']['hit3']
        focus='occurrences-binary' if mode=='seen' else 'transfer-static'
        print(mode,record['eligible'],{k:round(v['macro'],2) for k,v in summary['scores'].items()},
              summary['differences'][focus])
    receipt(OUT/'results.json',dict(done=now(),seconds=perf_counter()-t,results=results,lock=LOCK,
           source=sha(Path(__file__)),local_remote_exact=True,api_cny=0,llm_tokens=0,
           limits='Both cohorts can draw from the same commits. Never pool anchors as independent outcomes. '
           'Code subset and project breakdowns are auxiliary. All rankings use observed prefixes only.'))


if __name__=='__main__':
    assert __debug__
    local() if '--local' in sys.argv else run()
