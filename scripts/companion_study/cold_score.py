"""Compare acquisition coverage separately from the three suggestions shown."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from .cold import arrays,load,OUT,read,sha,save,now,tr
from .cold_predict import compute,rp
from .score import relevance,paired
from scripts.return_study.paths import receipt

LOCK='b192591b7ab2a9fcde21e8757f221c2317fb9814ac46b10908528c675f164771'


def local():
    start=perf_counter()
    lock=read(OUT/'cold.lock.json')
    assert sha(OUT/'cold.lock.json')==LOCK
    x,sizes=arrays('unseen')
    data,names=compute(x,sizes,read(OUT/'heads.json'),lock)
    path=OUT/'local.npz'
    with path.open('xb') as out:
        np.savez_compressed(out,**data)
    save(OUT/'local.json',dict(done=now(),seconds=perf_counter()-start,lock=LOCK,
                  code=sha(Path(__file__)),output=sha(path),methods=names))
    print(len(sizes),names)


def verify():
    meta=read(OUT/'done.json')
    other=read(OUT/'local.json')
    assert (OUT/'infer.exit').read_text().strip()=='0'
    assert meta['lock']==other['lock']==sha(OUT/'cold.lock.json')==LOCK
    assert meta['methods']==other['methods']
    assert sha(OUT/'local.npz')==other['output'] and sha(OUT/'predicted.npz')==meta['output']
    with np.load(OUT/'predicted.npz') as a,np.load(OUT/'local.npz') as b:
        assert np.array_equal(a['choices'],b['choices']) and np.array_equal(a['values'],b['values'])
        return a['choices'],a['values'],meta['methods']


def score():
    start=perf_counter()
    pred,values,names=verify()
    rows=load('unseen')
    assert sha(OUT/'unseen.cold.gz')==read(OUT/'cold.lock.json')['labels']
    y=relevance(rows,pred)
    sizes=np.array([r['n'] for r in rows])
    starts=np.cumsum(sizes)-sizes
    projects=np.asarray([r['repo'] for r in rows])
    known=np.asarray([len(r['eligible']) for r in rows])
    total=np.asarray([len(r['all_targets']) for r in rows])
    no_peer=np.asarray([r['first_in_folder'] for r in rows])
    original=np.array([len(set(r['eligible'])&set(r['baseline'])) for r in rows])
    expanded=np.array([len(set(r['eligible'])&set(r['order'])) for r in rows])
    assert all(len(r['baseline'])==len(r['order']) for r in rows)
    results={}
    for group,keep in [('all',known>0),('within_folder',(known>0)&~no_peer),('unseen_folder',(known>0)&no_peer),
                       ('one',known==1),('several',known>1),('including_new',total>0)]:
        active=projects[keep]
        denom=known[keep] if group!='including_new' else total[keep]
        scores={}
        for k in ['hit1','hit3','recall3']:
            z={'hit1':y[keep,:,0],'hit3':y[keep].max(axis=2),'recall3':y[keep].sum(axis=2)/denom[:,None]}[k]
            d={}
            for i,name in enumerate(names):
                d[name]=dict(macro=100*float(np.mean([z[active==repo,i].mean() for repo in sorted(set(active))])),
                     pooled=100*float(z[:,i].mean()),sum=float(z[:,i].sum()))
            base=z[:,names.index('transfer')].astype(float)
            contrasts={name:paired(active,100*(base-z[:,names.index(name)])) for name in
                       ('static','siblings','shuffled','shuffle_walk','text','paths')}
            scores[k]=dict(methods=d,transfer_gain_pp=contrasts)
        base=(original[keep]>0).astype(int)
        new=(expanded[keep]>0).astype(int)
        discovery=dict(base=int(base.sum()),expanded=int(new.sum()),
            gained=int(((new-base)>0).sum()),lost=int(((new-base)<0).sum()),
            hit_gain_pp=paired(active,100*(new-base)),
            recall_gain_pp=paired(active,100*(expanded[keep]-original[keep])/denom))
        results[group]=dict(n=int(keep.sum()),projects=len(set(active)),scores=scores,discovery=discovery)
        a=scores['hit3']
        print(group,int(keep.sum()),len(set(active)),*(round(a['methods'][k]['macro'],2)
                for k in ('text','static','siblings','transfer','shuffled')),
                np.round(a['transfer_gain_pp']['static']['bounds'],2),int(base.sum()),int(new.sum()))
    selective={}
    for name in ('static','siblings','transfer'):
        i=names.index(name)
        p=rp.sigmoid(values[starts+pred[:,i,0],i])
        keep=p>.50
        selective[name]=dict(n=len(rows),accepted=int(keep.sum()),correct=int(y[keep,i,0].sum()),
            unknown_false_accept=int((keep & (known==0)).sum()))
    receipt(OUT/'results.json',dict(results=results,checks=selective,n=len(rows),
        seconds=perf_counter()-start,done=now(),code=sha(Path(__file__)),lock=LOCK,
        remote=read(OUT/'done.json'),local_remote_exact=True,
        limitation='Previously inactive means outside last 512 indexable changes or removed. '
            'Primary trigger is an addition. Candidate paths and targets are strictly separate at inference.'))


if __name__=='__main__':
    assert __debug__
    if '--local' in sys.argv:
        local()
    else:
        score()
