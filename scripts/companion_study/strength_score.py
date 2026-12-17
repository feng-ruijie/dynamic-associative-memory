"""Compare one-field doses with unchanged cases and frozen rankers."""
from time import perf_counter
from pathlib import Path
import sys
import numpy as np
from .peers import load
from .strength import OUT,RUN,MORE,PREVIOUS,read,sha,save,now,ROOT
from .strength_run import infer
from .score import paired,relevance
from scripts.return_study.paths import receipt,EXP

LOCK='856dcc477a3ca462772925cd5913b3e0a92515377c4798acfa5e02615b1dfad5'


def local():
    spec=read(OUT/'strength.lock.json')
    assert sha(OUT/'strength.lock.json')==LOCK
    heads = {k:read((RUN if k in PREVIOUS else OUT)/(k+'.trees.json')) for k in spec['methods']}
    for part,base in [('test',RUN),('fresh',MORE)]:
        t=perf_counter()
        with np.load(base/(part+'.npz')) as z:
            values,names=infer(z['X'],z['sizes'].astype(int),heads)
        path=OUT/(part+'.local.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,**values)
        save(OUT/(part+'.local.json'),dict(output=sha(path),methods=names,done=now(),seconds=perf_counter()-t,
              lock=LOCK,script=sha(Path(__file__))))
        print(part,len(values['choices']),round(perf_counter()-t,1),flush=True)


def evaluate():
    start=perf_counter()
    assert sha(OUT/'strength.lock.json')==LOCK and (OUT/'run.exit').read_text().strip()=='0'
    combined=[]
    reports={}
    for part,base in [('test',RUN),('fresh',MORE)]:
        loc=read(OUT/(part+'.local.json'))
        remote=read(OUT/(part+'.done.json'))
        assert loc['lock']==remote['lock']==LOCK and loc['methods']==remote['methods']
        names=loc['methods']
        a,b=OUT/(part+'.local.npz'),OUT/(part+'.predicted.npz')
        assert sha(a)==loc['output'] and sha(b)==remote['output']
        with np.load(a) as p,np.load(b) as q:
            assert all(np.array_equal(p[k],q[k]) for k in ('choices','multiple'))
            top=q['choices']
            vary=q['multiple'].astype(bool)
        old=read(base/'done.json')
        with np.load(base/('decisions.npz' if part=='test' else 'out.npz')) as source:
            for method in ['complete','cohort']:
                assert np.array_equal(top[:,names.index(method)],source['choices'][:,old.get('names',old.get('methods')).index(method)])
        rows=load(part)
        hits=relevance(rows,top)
        keep=np.asarray([bool(r['eligible']) for r in rows])
        projects=np.asarray([r['repo'] for r in rows])
        subsets={'known':keep,'variable':keep&vary,
                 'no_history':keep&np.asarray([not r['linked'] for r in rows])}
        combined.append((hits[keep],projects[keep],vary[keep]))
        reports[part]=dict(remote=remote,local=loc,
            results={k:panels(hits[mask],projects[mask],names) for k,mask in subsets.items()})
    all_hits,all_projects,vary=map(np.concatenate,zip(*combined))
    reports['pooled']=dict(known=panels(all_hits,all_projects,names),
                           variable=panels(all_hits[vary],all_projects[vary],names))
    receipt(OUT/'summary.json',dict(done=now(),seconds=perf_counter()-start,script=sha(Path(__file__)),
                 lock=LOCK,reports=reports,all_remote_scores_verified=True))
    for part in ['known','variable']:
        s=reports['pooled'][part]
        print(part,s['n'],s['repos'],s['hit3']['scores'],s['hit3']['intervals'])


def panels(hits,group,names):
    result = dict(n=len(group),repos=len(set(group)))
    for k in (1,3):
        values=hits[:,:,:k].max(axis=2)
        scores = {name:dict(correct=int(values[:,i].sum()),
                  macro=100*float(np.mean([values[group==p,i].mean() for p in sorted(set(group))])))
                  for i,name in enumerate(names)}
        comparisons={}
        for a,b in [('occurrences','binary'),('occurrences','rewired_count'),('days','binary'),
                    ('decay','occurrences'),('decay_days','days'),('complete','cohort')]:
            delta=values[:,names.index(a)].astype(int)-values[:,names.index(b)]
            comparisons[a+'-'+b]=paired(group,100*delta)
        result['hit'+str(k)]=dict(scores=scores,intervals=comparisons)
    return result


def archive():
    f=EXP/'companion-strength-20261215.json'
    files=list(OUT.glob('*.*'))+[Path(__file__),Path(__file__).with_name('strength.py'),
            Path(__file__).with_name('strength_run.py'),RUN/'test.npz',MORE/'fresh.npz',
            RUN/'test.labels.gz',MORE/'fresh.labels.gz',RUN/'train.npz',RUN/'train.labels.gz']
    files.extend(RUN/(k+'.trees.json') for k in PREVIOUS)
    save(f,dict(status='complete',recorded=read(f)['recorded'] if f.exists() else now(),
        raw=OUT.relative_to(ROOT).as_posix(),specification=read(OUT/'strength.lock.json'),
        results=read(OUT/'summary.json'),artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in files}))
    print(f.name,sha(f))


if __name__=='__main__':
    assert __debug__
    if '--local' in sys.argv:
        local()
    else:
        evaluate()
        archive()
