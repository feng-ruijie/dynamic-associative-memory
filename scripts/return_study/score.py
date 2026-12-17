"""Compare locked estimates only after local and remote parity."""
from pathlib import Path
from time import perf_counter
import numpy as np
from .audit import validate, LOCK
from .paths import RUN, read, now, sha, receipt, DAY


def compare(rows, deltas, keep):
    """Paired component bootstrap. Each set of deltas shares the same draws."""
    keys = np.array([r['cluster'] for r in rows])[keep]
    _, group = np.unique(keys,return_inverse=True)
    counts = np.bincount(group).astype(float)
    table = np.column_stack([np.bincount(group,weights=d[keep]) for d in deltas.values()])
    gen = np.random.default_rng(20261215)
    draws = []
    for _ in range(100):
        take = gen.integers(0,len(counts),size=(100,len(counts)))
        nk = counts[take].sum(axis=1)
        draws.append(np.column_stack([table[:,i][take].sum(axis=1)/nk for i in range(table.shape[1])]))
    lo,hi = np.percentile(np.vstack(draws),[2.5,97.5],axis=0)
    return {k:dict(mean=float(d[keep].mean()),interval=[float(lo[i]),float(hi[i])],
                   components=len(counts)) for i,(k,d) in enumerate(deltas.items())}


def evaluate(part,lock):
    labels = RUN/(part+'.labels.json')
    assert sha(labels)==lock['labels'][part]
    rows = read(labels)
    meta = read(RUN/(part+'.done.json'))
    names = meta['methods']
    y = np.asarray([r['answer'] for r in rows])
    sizes = np.array([r['choices'] for r in rows])
    starts = np.cumsum(sizes)-sizes
    returning = np.array([r['returning'] for r in rows])
    gap = np.array([r['gap'] for r in rows])
    wording = np.array([r['n_terms'] for r in rows])
    assert np.array_equal(y>=0,returning)
    with np.load(RUN/(part+'.forecast.npz'),allow_pickle=False) as z:
        guesses,peaks,known,votes = [z[n] for n in ('choices','peaks','known','votes')]
    assert guesses.shape==(len(y),len(names)) and np.all((guesses>=0)&(guesses<sizes[:,None]))
    assert np.allclose(np.add.reduceat(votes,starts,axis=0),1.,atol=2e-6)
    win = {k:(guesses[:,i]==y).astype(int) for i,k in enumerate(names)}
    terminal = {}
    for i,row in enumerate(rows):
        if returning[i]:
            terminal[row['user'],row['repo']] = i
    last = np.zeros(len(y),bool)
    last[list(terminal.values())] = True
    parts = dict(rolling=returning, switch=y>0, stay=y==0, terminal=last,
        blank=(wording==0)&returning, present=(wording>0)&returning,
        short=(wording>0)&(wording<=10)&returning, day=gap>=DAY, week=gap>=7*DAY,
        non_api=returning&np.array([r['channel']!='api_call_received' for r in rows]),
        ties=returning&np.array([r['tied'] for r in rows]))
    comparisons = [('response','adaptive'),('response','timing'),('response','direct_matched'),
                   ('response','full'),('full','adaptive'),('full','static'),('response','last_completed')]
    if part=='test':
        comparisons += [('response','shuffle'),('response','shuffle_response'),('response','shuffle_history')]
    stats = {}
    for name, mask in parts.items():
        if not mask.any():
            continue
        count = int(mask.sum())
        hits = {k:int(w[mask].sum()) for k,w in win.items()}
        diffs = {a+'-'+b:100*(win[a]-win[b]) for a,b in comparisons}
        detail = (part=='test' and name not in ('ties','non_api')) or name in ('rolling','switch','stay')
        ci = compare(rows,diffs,mask) if detail else {}
        flips = {key:dict(gained=int((v[mask]>0).sum()),lost=int((v[mask]<0).sum())) for key,v in diffs.items()}
        stats[name] = dict(n=count,correct=hits,paired_interval_pp=ci,flips=flips)
        if name in ('rolling','switch','stay','short','week','terminal','present'):
            print(part,name,count,*(hits[k] for k in ('adaptive','full','timing','response')),
                  np.round(ci.get('response-adaptive',{}).get('interval',[]),2),flush=True)
    nll = {}
    for k in ('adaptive','timing','response','response_mle','full','static'):
        probs = votes[starts[returning]+y[returning],names.index(k)]
        nll[k] = float(-np.log(np.maximum(probs,1.e-12)).mean())
    selective = {}
    prices = {}
    for key in ['timing','response','response_mle','clocks','static','full','direct_matched']:
        i = names.index(key)
        confidence = peaks[:,i]*known[:,i]
        selected = confidence>.8
        missed = selected & (guesses[:,i]!=y)
        cost = (~selected).astype(float)+5.*missed
        prices[key] = cost
        selective[key] = dict(total=len(y),accepted=int(selected.sum()),wrong=int(missed.sum()),
             false_known=int(((y<0)&selected).sum()),eligible_errors=int(((y>=0)&missed).sum()),
             right=int((selected & ~missed).sum()),expected_cost=float(cost.mean()),
             coverage=float(selected.mean()),conditional_accuracy=1.-float(missed.sum()/max(selected.sum(),1)),
             masked_brier=float(np.square(confidence-win[key]).mean()),
             p_known_brier=float(np.square(known[:,i]-returning).mean()))
    open_ci = compare(rows,{'cost_vs_ask':prices['response']-1.,
             'cost_vs_timing':prices['response']-prices['timing'],
             'cost_vs_full':prices['response']-prices['full']},np.ones(len(rows),bool))
    idx = np.flatnonzero(returning)
    groups = np.array([r['repo']+'/'+r['user'] for r in rows])[idx]
    _,inv,n = np.unique(groups,return_inverse=True,return_counts=True)
    macro = {k:float((np.bincount(inv,weights=v[idx])/n).mean()) for k,v in win.items()}
    return dict(total=len(y),new_or_unlisted=int((y<0).sum()),workspaces=len(terminal),
                known=stats,log_loss=nll,macro=macro,selective=selective,
                selective_cost_difference=open_ci,forecast=meta,labels=sha(labels))


def main():
    start = perf_counter()
    validate(check=True)
    lock = read(RUN/'context.lock.json')
    scores = {k:evaluate(k,lock) for k in lock['splits']}
    receipt(RUN/'results.json',dict(done=now(),seconds=perf_counter()-start,
            lock=LOCK,script=sha(Path(__file__)),results=scores))


if __name__ == '__main__':
    assert __debug__
    main()
