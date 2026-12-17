"""Learn which context keys remain predictive across accepted uses."""
from collections import defaultdict
from dataclasses import dataclass
from math import exp, log, isfinite
from .task_resume import _replay, plan


@dataclass(frozen=True)
class Routine:
    distribution: dict
    weights: dict
    evidence: tuple
    observations: int

    def choice(self, threshold):
        if not isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('Invalid minimum support')
        keys = sorted(self.distribution, key=self.distribution.get, reverse=True)
        if not keys or self.distribution[keys[0]] < threshold:
            return None
        if len(keys) > 1 and self.distribution[keys[0]]-self.distribution[keys[1]] < 1e-9:
            return None
        return keys[0]


def infer(tasks, visits, query, *, limit=6):
    """Mix view, context and joint associations using past one-step predictive loss.

    visits: (event ID, observed task, view, context) in chronological order.
    Never replay a proposed choice as an observation. Empty keys do not match.
    """
    tasks = sorted(set(tasks))
    if not tasks or limit < 1:
        raise ValueError('Expected candidates and a positive evidence budget')
    n = len(tasks)
    visits = [(k, t, v, c) for k,t,v,c in visits if t in tasks]
    def keys(view, ctx):
        yield 'all', ()
        if view:
            yield 'view', (view,)
        if ctx:
            yield 'context', (ctx,)
        if view and ctx:
            yield 'joint', (view,ctx)

    # One score per projection and time scale. Updates always use a forecast made
    # before the next observation. Long histories forget obsolete evidence.
    pools = defaultdict(dict)
    losses = defaultdict(float)
    def lookup(kind, key, decay, i):
        index = (kind, key, decay)
        counts = pools[index]
        values = {t: v*decay**(i-j-1) for t,(j,v) in counts.items()}
        total = sum(values.values())
        return values, total

    epochs = (('long', .985), ('short', .55))
    for i, (_, task, view, ctx) in enumerate(visits):
        for kind, key in keys(view, ctx):
            for _, decay in epochs:
                values, total = lookup(kind, key, decay, i)
                p = (values.get(task, 0.)+.5)/(total+n*.5)
                losses[kind,decay] = .94*losses[kind,decay]+log(p*n)
                pools[kind,key,decay][task] = i, values.get(task, 0.)+1.

    arms = []
    for kind, key in keys(*query):
        for name, decay in epochs:
            values, total = lookup(kind, key, decay, len(visits))
            if not total:
                continue
            p = {t:(values.get(t,0.)+.5)/(total+n*.5) for t in tasks}
            strength = .8*losses[kind,decay]+log(total/(total+1.))
            arms.append((kind, key, name, decay, p, strength))
    if not arms:
        return Routine({}, {}, (), len(visits))
    peak = max(x[-1] for x in arms)
    norm = sum(exp(x[-1]-peak) for x in arms)
    evidence = defaultdict(float)
    result = {t:0. for t in tasks}
    weights = {}
    for kind, key, name, decay, p, strength in arms:
        w = exp(strength-peak)/norm
        weights[kind+'_'+name] = w
        for t in tasks:
            result[t] += p[t]*w
        hits = [(i, decay**(len(visits)-1-i)) for i, (_,_,v,c) in enumerate(visits)
                if (kind,key) in keys(v,c)]
        total = sum(z for _,z in hits)
        for i, z in hits:
            evidence[i] += w*z/total
    rank = sorted(evidence, key=lambda i:(-evidence[i],-i))[:limit]
    return Routine(result, weights, tuple(visits[i][0] for i in sorted(rank)), len(visits))


def suggest(events, request, *, threshold, limit=6):
    """Propose only. The caller supplies the trusted active view and optional second cue."""
    project = request['project']
    visible = [e for e in events if e['time'] < request['time'] and e['project'] == project]
    tasks, pinned, history = _replay(visible, project)
    fallback, _ = plan(visible, request, policy='ask')
    if request.get('task') is not None or pinned or len(tasks) <= 1:
        return fallback, None
    q = request.get('active_view'), request.get('context')
    past = [(r['id'], r['task'], r.get('view'), r.get('context')) for r in history]
    trial = infer(tasks, past, q, limit=limit)
    chosen = trial.choice(threshold)
    if chosen is None or not any(q):
        return fallback, trial
    return plan(visible, dict(request,task=chosen), policy='ask')[0], trial
