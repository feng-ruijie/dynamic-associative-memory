"""NumPy-only request-dependent mixture for task recall. No labels or task IDs."""
import numpy as np

EXPERTS = ('latest', 'text', 'frequency', 'dynamic', 'return')
SIGNALS = ('choices', 'silence', 'short', 'exact', 'best', 'text_margin', 'text_advantage',
           'same_channel', 'latest_rate', 'latest_streak', 'other_rate', 'cue_advantage',
           'support_advantage', 'transition_advantage', 'alternation', 'history',
           'frequency_recent', 'dynamic_recent', 'dynamic_confidence', 'return_confidence',
           'return_text', 'return_cue', 'return_age', 'return_agreement', 'association_shift')


def _tree(inputs, forest):
    output = np.full(len(inputs), forest['bias'], dtype=float)
    for nodes in forest['trees']:
        stack = [(0, np.arange(len(inputs)))]
        while stack:
            node, ids = stack.pop()
            feature, cut, left, right, value, leaf = nodes[node]
            if leaf:
                output[ids] += value
            else:
                take = inputs[ids, feature] <= cut
                if take.any():
                    stack.append((left, ids[take]))
                if not take.all():
                    stack.append((right, ids[~take]))
    return output


def _softmax(z, starts, sizes):
    p = np.exp(z - np.repeat(np.maximum.reduceat(z, starts), sizes))
    return p / np.repeat(np.add.reduceat(p, starts), sizes)


def winners(values, starts, sizes):
    """Resolve ties by input order (most recent first in the session roster)."""
    best = np.maximum.reduceat(values, starts)
    pos = np.flatnonzero(values == np.repeat(best, sizes))
    return pos[np.searchsorted(pos, starts)]


def margins(x, sizes, forests):
    starts = np.cumsum(sizes) - sizes
    peak = np.maximum.reduceat(x, starts, axis=0)
    mean = np.add.reduceat(x, starts, axis=0) / sizes[:, None]
    augmented = [x, x-np.repeat(peak, sizes, axis=0), x-np.repeat(mean, sizes, axis=0)]
    return {name: _tree(np.column_stack([m[:, :n] for m in augmented]), forest)
            for name, (n, forest) in forests.items()}


def components(x, sizes, columns, scores):
    """Return candidate-by-expert masses and a single observable vector per request."""
    sizes = np.asarray(sizes, dtype=int)
    if (x.shape != (sizes.sum(), len(columns)) or not sizes.size or sizes.min() < 2
            or not np.isfinite(x).all()):
        raise ValueError('Need finite multi-task features')
    starts = np.cumsum(sizes) - sizes
    col = {name: x[:, i] for i, name in enumerate(columns)}
    recent = col['position'] == 1
    if not (np.add.reduceat(recent.astype(int), starts) == 1).all():
        raise ValueError('Require one latest visit per request')
    latest = np.flatnonzero(recent)
    def peak(a):
        return np.maximum.reduceat(a, starts)

    def advantage(a):
        return peak(np.where(recent, -np.inf, a)) - a[latest]

    def dist(a):
        return _softmax(a, starts, sizes)

    text = col['best']
    first = winners(text, starts, sizes)
    rest = text.copy()
    rest[first] = -np.inf
    freq = dist(scores['frequency'])
    dynamic = dist(scores['dynamic'])
    # A switch-specific expert gets zero probability on the latest task.
    old = dist(np.where(recent, -np.inf, scores['return']))
    candidate = winners(old, starts, sizes)
    features = np.column_stack([
        np.log(sizes), -col['age'][latest], col['recent_short'][latest], peak(col['exact']),
        peak(text), peak(text)-peak(rest), advantage(text), col['view'][latest],
        col['local_rate'][latest], col['continuity'][latest],
        peak(np.where(recent, 0., col['local_rate'])), advantage(col['cue_lift']),
        advantage(np.log1p(col['word_support'])), advantage(col['resume']),
        peak(col['alternation']), np.log1p(np.add.reduceat(np.expm1(col['count']), starts)),
        freq[latest], dynamic[latest], peak(dynamic), peak(old),
        text[candidate], col['cue_lift'][candidate], -col['age'][candidate],
        (text[candidate] == peak(text)) & (text[candidate] > 0), dynamic[latest]-freq[latest]
    ])
    votes = np.column_stack([recent, dist(10.*text), freq, dynamic, old])
    if not np.isfinite(features).all() or not np.isfinite(votes).all():
        raise ValueError('Invalid expert inputs')
    return votes, features


def weights(features, policy):
    if policy['signals'] != list(SIGNALS) or policy['experts'] != list(EXPERTS):
        raise ValueError('Incompatible expert or signal order')
    x = np.clip((features-policy['mean'])/policy['scale'], -4., 4.)
    z = x @ np.asarray(policy['coef']) + policy['bias']
    w = np.exp(z-z.max(axis=1, keepdims=True))
    if not np.isfinite(w).all():
        raise ValueError('Invalid mixture')
    return w/w.sum(axis=1, keepdims=True)


def combine(votes, sizes, w):
    return (votes * np.repeat(w, sizes, axis=0)).sum(axis=1)


def predict(x, sizes, columns, forests, policy):
    """Shared live and offline path. Scores are relative masses, not certainties."""
    sizes = np.asarray(sizes, dtype=int)
    x = np.asarray(x, dtype=np.float32).astype(float)
    votes, signals = components(x, sizes, columns, margins(x, sizes, forests))
    w = weights(signals, policy)
    return combine(votes, sizes, w), w, votes
