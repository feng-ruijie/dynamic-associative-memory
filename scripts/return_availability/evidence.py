"""Evaluate with observed earlier choices only, grouping simultaneous activity."""
from itertools import groupby
import numpy as np
from associative_memory import receipt_trust as trust, return_policy as rp
from .sample import RUN, sha, read

LOCKS = dict(validation='838fa2ebb961b9361bc8492662c582079a9165a12af928a53d54586c6dd14ffe',
             field='6318a00e6742340a39e5efa0167d0155be6e09352a9a32dc89705d89956c84dd')


def load(part):
    lock = RUN/(part+'.lock.json')
    assert sha(lock)==LOCKS[part]
    meta = read(lock)
    assert (RUN/(part+'.exit')).read_text().strip()=='0'
    assert sha(RUN/(part+'.labels.json'))==meta['labels']
    assert all(sha(RUN/k)==h for k,h in meta['files'].items() if k.endswith('.npz'))
    reports = read(RUN/(part+'.complete.json'))['records']
    for key in ['unaware']+meta['conditions']:
        row = reports[key]
        assert row==read(RUN/(part+'-'+key+'.done.json'))
        assert row['lock']==LOCKS[part] and row['output']==sha(RUN/(part+'-'+key+'.out.npz'))
    with np.load(RUN/(part+'-base.npz')) as z:
        x,sizes = z['x'],z['sizes'].astype(int)
    return read(RUN/(part+'.labels.json')),x,sizes,meta['conditions']


def outcome_features(rows,sizes,arrival,receipt):
    history = trust.TrustHistory()
    offset = np.cumsum(sizes)-sizes
    signals = np.zeros((len(rows),len(trust.PAST)))
    workspace = None
    for key, group in groupby(enumerate(rows),key=lambda z:(z[1]['user'],z[1]['repo'],z[1]['tick'])):
        if workspace!=key[:2]:
            workspace = key[:2]
            history.reset()
        updates = []
        for index,row in group:
            channel = row['channel']
            signals[index] = history.signals(channel)
            start = offset[index]
            end = start+sizes[index]
            forecast = trust.Decision(tuple(range(sizes[index])),arrival[start:end],receipt[start:end],channel)
            updates.append(forecast.outcome(row['answer']))
        for outcome in updates:
            history.update(outcome)
    return signals


def prepare(part, rows, x, sizes, condition):
    def scores(key):
        with np.load(RUN/(part+'-'+key+'.out.npz')) as z:
            values = z['mass'].astype(float)
            assert np.array_equal(rp.choose(values,sizes)[0],z['top'])
            return values,z['known'].astype(float)
    p,a = scores('unaware')
    q,b = scores(condition)
    with np.load(RUN/(part+'-'+condition+'.npz')) as z:
        current = trust.present(x,z['x'].astype(float),sizes,p,q,a,b)
    past = outcome_features(rows,sizes,p,q)
    return np.column_stack([current,past]),p,q,a,b
