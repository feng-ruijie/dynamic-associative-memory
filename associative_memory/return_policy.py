"""Portable candidate scores, conditional return forecasts and open-set confidence."""
import numpy as np


def sigmoid(values):
    return 1./(1.+np.exp(-np.clip(values, -40., 40.)))


def aggregate(x, sizes, kind):
    """Rank candidates or predict one binary decision per request."""
    starts = np.cumsum(sizes)-sizes
    if kind in ('switch','known'):
        other = x[~np.isin(np.arange(len(x)), starts)]
        off = starts-np.arange(len(starts))
        return np.column_stack([x[starts], other[off], np.maximum.reduceat(other,off,axis=0),
                                np.add.reduceat(other,off,axis=0)/(sizes-1)[:,None]])
    mean = np.add.reduceat(x,starts,axis=0)/sizes[:,None]
    peak = np.maximum.reduceat(x,starts,axis=0)
    return np.column_stack([x,x-np.repeat(peak,sizes,axis=0),x-np.repeat(mean,sizes,axis=0)])


def tree_logits(x, forest):
    # For live single-request prediction, traversing one candidate at a time
    # avoids allocating thousands of temporary index arrays.
    raw = np.full(len(x),forest['bias'],dtype=float)
    if len(x) <= 10:
        for i, row in enumerate(x):
            for tree in forest['trees']:
                node = 0
                while True:
                    col, threshold, l, r, value, leaf = tree[node]
                    if leaf:
                        raw[i] += value
                        break
                    node = l if row[col] <= threshold else r
        return raw
    for tree in forest['trees']:
        stack = [(0,np.arange(len(x)))]
        while stack:
            node, idx = stack.pop()
            col, threshold, l, r, value, leaf = tree[node]
            if leaf:
                raw[idx] += value
            elif len(idx):
                take = x[idx,col] <= threshold
                stack.extend([(l,idx[take]),(r,idx[~take])])
    return raw


def raw_predictions(x, sizes, pack):
    starts = np.cumsum(sizes)-sizes
    if x.ndim!=2 or len(x)!=int(sizes.sum()) or not len(sizes) or min(sizes)<2 or not np.isfinite(x).all():
        raise ValueError('Expect finite multi-task inputs')
    base = x[:,pack['columns']].astype('f4').astype(float)
    if not np.all(x[starts,1]==1.):
        raise ValueError('Latest task must come first')
    outputs = {}
    for name in ('point','switch'):
        features = aggregate(base,sizes,name)
        for key in (('point','older') if name=='point' else ('switch','known')):
            if key in pack:
                outputs[key] = tree_logits(features,pack[key])
    return outputs


def normalize(values,sizes):
    starts = np.cumsum(sizes)-sizes
    return values/np.repeat(np.add.reduceat(values,starts),sizes)


def masses(raw,sizes,settings):
    starts = np.cumsum(sizes)-sizes
    point = normalize(sigmoid(raw['point']),sizes)
    if 'switch' not in raw:
        return point, None
    old = sigmoid(raw['older'])
    old[starts] = 0.
    conditional = normalize(old**settings['power'],sizes)
    p_switch = sigmoid(raw['switch']+settings['bias'])
    conditional *= np.repeat(p_switch,sizes)
    conditional[starts] = 1.-p_switch
    alpha = settings['cascade']
    combined = alpha*conditional+(1.-alpha)*point
    return combined, sigmoid(raw['known']) if 'known' in raw else None


def choose(values, sizes):
    starts = np.cumsum(sizes)-sizes
    peak = np.maximum.reduceat(values,starts)
    tied = np.flatnonzero(values==np.repeat(peak,sizes))
    return tied[np.searchsorted(tied,starts)]-starts, peak


def decision(values,sizes,known,threshold):
    choice, score = choose(values,sizes)
    confidence = score if known is None else known*score
    return np.where(confidence>threshold,choice,-1),confidence
