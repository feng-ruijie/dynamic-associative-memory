"""Replay multiple delivery channels on identical events, without revealing the regime."""
from itertools import groupby
from pathlib import Path
from random import Random
from time import perf_counter
import sys
import numpy as np
from associative_memory import session_context as ctx, return_receipts as rr, session_recall as sr
from .sample import RUN, OLD, save, now, sha, read, blocks

CONDITIONS = dict(validation=['native','lag5','lag45','lost35','offline'],
                  field=['native','lag15','lost70','batch','failure','offline'])


def delivery(end,regime,noise,idx):
    if end is None or regime=='offline':
        return None
    if regime=='failure':
        return end if idx<12 else None
    if regime=='native':
        return end
    if regime=='batch':
        # Same global per-workspace polling interval, acknowledgements can arrive together.
        granularity = 30*60000
        return ((end+granularity-1)//granularity)*granularity
    if regime.startswith('lost'):
        return end if noise>=float(regime[4:])/100 else None
    if regime.startswith('lag'):
        return end+int(regime[3:])*60000
    raise ValueError('Unknown delivery scenario')


def build(part):
    start = perf_counter()
    regimes = CONDITIONS[part]
    labels,x = [],[]
    variants = {k:[] for k in regimes}
    for workspace in blocks(part):
        history = sorted(workspace['history'],key=lambda e:e[0])
        rng = Random(int(workspace['user']+workspace['repo'],16)+230114)
        order = []
        model = ctx.ContextRecall()
        for tick, source in groupby(history,key=lambda e:e[0]):
            batch = list(source)
            roster,events = model.visible(tick)
            if len(roster)>=2:
                recent = [event for event in order[-128:] if tick-event[0]<=30*sr.DAY and event[1] in roster]
                assert len(recent)==len(events)
                for _,idx,t,channel,tokens,_ in batch:
                    answer = roster.index(t) if t in roster else -1
                    assert (answer>=0)==bool(idx and answer>=0)
                    labels.append(dict(user=workspace['user'],repo=workspace['repo'],cluster=workspace['cluster'],
                                 tick=tick,choices=len(roster),answer=answer,n_terms=len(tokens),channel=channel))
                    x.append(model.design(tick,channel,tokens)[1])
                    for k in regimes:
                        available = [rr.Activity(a,b,c,delivered[k]) for a,b,c,delivered in recent]
                        variants[k].append(rr.describe(available,roster,tick,channel))
            for _,_,t,ch,tokens,end in batch:
                model.observe(sr.Visit(tick,t,ch,tuple(tokens)))
                noise = rng.random()
                order.append((tick,t,ch,{k:delivery(end,k,noise,len(order)) for k in regimes}))
    size = np.array([r['choices'] for r in labels],dtype='u1')
    base = dict(x=np.concatenate(x),sizes=size)
    if part=='validation':
        for suffix,matrix in [('',base['x']),('.time',np.concatenate(variants['native']))]:
            with np.load(OLD/('validation'+suffix+'.npz')) as old:
                assert np.array_equal(old['x'],matrix)
        assert all(all(a[k]==b[k] for k in a) for a,b in zip(labels,read(OLD/'validation.labels.json'),strict=True))
    files = {}
    for k in ['base']+regimes:
        path = RUN/(part+'-'+k+'.npz')
        with path.open('xb') as dst:
            np.savez_compressed(dst,**(base if k=='base' else dict(x=np.concatenate(variants[k]))))
        files[path.name] = sha(path)
    save(RUN/(part+'.labels.json'),labels)
    meta = dict(split=part,n=len(labels),shape=base['x'].shape,done=now(),seconds=perf_counter()-start,
                design=sha(Path(__file__)),files=files,labels=sha(RUN/(part+'.labels.json')),
                policy='Same task sequence, selections and timestamps. Delivery changes only when an earlier '
                       'completion becomes visible. Per-event erasure seed based on the pseudonymous workspace.')
    save(RUN/(part+'.design.json'),meta)
    print(part,len(labels),meta['seconds'],flush=True)


if __name__=='__main__':
    assert __debug__
    build(sys.argv[1])
