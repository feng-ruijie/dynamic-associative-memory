"""Features available before a task is selected. All state is scoped to one workspace."""
from collections import Counter, defaultdict
from math import log1p, exp, sqrt, cos, pi
import numpy as np

from . import session_recall as sr


CLOCK = ('is_review','is_comment','is_api','is_steer','text_available','request_size','recent_channel',
         'recent_idle','size','window','oldest','lifetime','hour_count','week_count','day_count',
         'minutes_since_prev','past_gap_mean','past_gap_std','cadence_diff','last_gap_diff',
         'phase_day','phase_week','days_active','task_share_day','other_intervening','time_tie',
         'closest_age_diff','next_age_diff','channel_seen_recently')
LINK = ('matches_initial','same_stream','recent_scope','stream_age','stream_mass','stream_ratio',
        'stream_streak','stream_preference','stream_prior','stream_return','stream_switch',
        'unconditional_repeat','gap_repeat','eligible_repeat','recent_repeat','recent_alternate',
        'repeat_count','context_affinity','transition_affinity','resume_affinity','from_stream',
        'after_stream','conditional_survival','revisit_distance','successive_run','previous_run',
        'active_span','previous_other','previous_from_other','recent_overlap','exclusive_match',
        'supporting_days','topic_coherence','topic_peak')
COLUMNS = sr.ALL + CLOCK + LINK
STATIC = tuple(range(len(sr.CONTENT+sr.FREQUENCY))) + tuple(range(len(sr.ALL),len(sr.ALL+CLOCK)))
DYNAMIC = tuple(i for i in range(len(COLUMNS)) if i not in STATIC)


def _age(delta):
    return log1p(delta/60000)


def _scale(rows):
    avg = sum(rows)/len(rows) if rows else 0.
    return avg, sqrt(sum((z-avg)**2 for z in rows)/max(len(rows),1))


def _clock(h, now, channel, words, tasks):
    indexes = defaultdict(list)
    for i, e in enumerate(h):
        indexes[e.task].append(i)
    clocks = {}
    recent = h[-1]
    prev = [now-e.when for e in h if e.channel == channel]
    common = [float('review' in channel), float('comment' in channel),
              float(channel == 'api_call_received'), float('steer' in channel),
              float(bool(words)), log1p(len(words)), float(recent.channel==channel),
              _age(now-recent.when), log1p(len(tasks)), _age(now-h[0].when)]
    last_times = [h[indexes[task][-1]].when for task in tasks]
    last_day = sum(now-e.when <= sr.DAY for e in h)
    for rank, task in enumerate(tasks):
        ix = indexes[task]
        ts = [h[j].when for j in ix]
        at = ts[-1]
        ages = [now-t for t in ts]
        gaps = [_age(b-a) for a,b in zip(ts,ts[1:])]
        lag = _age(now-at)
        gap,spread = _scale(gaps)
        phase = lambda p: sum(cos(2*pi*t/p) for t in ages)/len(ts)
        count = sum(t <= sr.DAY for t in ages)
        clocks[task] = common+[
            _age(now-ts[0]),_age(at-ts[0]),log1p(sum(t <= 3600000 for t in ages)),
            log1p(sum(t <= 7*sr.DAY for t in ages)),log1p(count),
            gaps[-1] if gaps else -1., gap,spread,abs(gap-lag) if gaps else -1.,
            abs(gaps[-1]-lag) if gaps else -1.,phase(sr.DAY),phase(7*sr.DAY),
            log1p(len({a//sr.DAY for a in ages})),count/max(last_day,1),
            log1p(len({e.task for e in h[ix[-1]+1:]})),float(last_times.count(at)>1),
            _age(last_times[rank-1]-at) if rank else -1.,
            _age(at-last_times[rank+1]) if rank+1<len(tasks) else -1.,
            _age(prev[-1]) if prev else -1.]
    return clocks


def _links(h, order, now, channel, tokens, tasks):
    n = len(h)
    latest = order[-1]
    dt = now-h[-1].when
    same = [i for i,e in enumerate(h) if e.channel==channel]
    paired = defaultdict(list)
    counts, source_counts, runs = Counter(order), Counter(), []
    query = set(tokens)
    sets = [set(e.tokens) for e in h]
    support = defaultdict(set)
    for i,(t,event) in enumerate(zip(order,h)):
        paired[t].append(i)
        for k in sets[i]&query:
            support[k].add(t)
        if not runs or runs[-1][0]!=t:
            runs.append([t,i,i])
        else:
            runs[-1][2] = i
    # Include only observed ordered transitions. The first visit at a
    # simultaneous timestamp has no unique predecessor within that group.
    prior = defaultdict(Counter)
    totals = Counter()
    def add(feature, task, weight=1.):
        prior[task][feature] += weight
        totals[feature] += weight
    for j in range(1,n):
        before = h[j-1]
        current = h[j]
        if current.when == before.when or (j+1<n and h[j+1].when == current.when):
            continue
        if j>=2 and h[j-2].when == before.when:
            continue
        t,src = order[j],order[j-1]
        repeat = t==src
        match = current.channel==channel
        weight = .93**(n-1-j)
        closeness = exp(-abs(_age(current.when-before.when)-_age(dt)))
        source_counts[src] += 1
        add('repeat', repeat)
        add('recent', repeat,weight)
        add('timed', repeat,weight*closeness)
        if j>=2:
            add('alt', (t==order[j-2] and not repeat),weight)
        if match:
            add('match',repeat,weight)
            add('resume',t,weight*closeness)
            if before.channel==h[-1].channel:
                add('context',t,weight)
            if src==latest:
                add('transition',t,weight*closeness)
        if before.channel==h[-1].channel:
            add('after',t,weight)
        if repeat:
            add('survive',t,weight)
        if src==latest and not repeat:
            add('away',t,weight)
    def fraction(key,t=True):
        return (prior[t][key]+.5)/(1.+totals[key])
    same_counts = Counter(order[j] for j in same)
    stream_total = len(same)
    stream_streak = 0
    for j in reversed(same):
        if order[j]!=order[same[-1]]:
            break
        stream_streak += 1
    by_task = {}
    for t in tasks:
        ix = paired[t]
        chosen = [j for j in ix if h[j].channel==channel]
        exposure = counts[t]/n
        share = same_counts[t]
        r = [row for row in runs if row[0]==t]
        this, previous = r[-1], (r[-2] if len(r)>1 else None)
        latest_word = (sets[ix[-1]] & query)
        query_words = set().union(*(sets[j]&query for j in ix))
        unique = {w for w in query_words if len(support[w])==1}
        sims = [len(sets[j]&query)/sqrt(max(1,len(sets[j])*len(query))) for j in ix]
        by_task[t] = [
            float(h[ix[0]].channel==channel),float(bool(same) and order[same[-1]]==t),
            1./(stream_total-same.index(chosen[-1])) if chosen else 0.,
            _age(now-h[chosen[-1]].when) if chosen else -1., log1p(share),
            share/max(1,stream_total), log1p(stream_streak) if same and order[same[-1]]==t else 0.,
            (share+1.)/(stream_total*exposure+1.),log1p(stream_total),
            fraction('match'),fraction('away',t),fraction('repeat'),fraction('timed'),
            log1p(totals['match']),fraction('recent'),fraction('alt'),log1p(totals['repeat']),
            fraction('context',t),fraction('transition',t),fraction('resume',t),
            float(h[ix[-1]].channel==h[-1].channel),fraction('after',t),
            prior[t]['survive']/max(source_counts[t],1),
            log1p(n-1-ix[-1]),log1p(this[2]-this[1]+1),
            log1p(previous[2]-previous[1]+1) if previous else 0.,
            _age(now-h[this[1]].when),float(len(runs)>1 and runs[-2][0]==t),
            log1p(len(r)),len(latest_word)/max(len(query),1),len(unique)/max(len(query),1),
            log1p(len({(now-h[j].when)//sr.DAY for j in chosen})),
            sum(sims)/len(sims),max(sims)]
    return by_task


class ContextRecall(sr.SessionRecall):
    """History updates only follow observed choices, never model predictions."""
    def design(self, now, channel, tokens, *, permutation=None):
        tasks,h = self.visible(now)
        if not tasks:
            return tasks, np.empty((0,len(COLUMNS)),dtype='f4')
        old = self.features(now,channel,tokens,permutation=permutation)
        if not tokens:
            # Two unavailable texts cannot establish an exact match.
            for data in old.values():
                data['exact'] = 0.
        order = [e.task for e in h]
        if permutation is not None:
            order = [order[i] for i in permutation]
        timing = _clock(h,now,channel,tokens,tasks)
        links = _links(h,order,now,channel,tokens,tasks)
        x = np.column_stack([sr.matrix(old),[timing[t] for t in tasks],[links[t] for t in tasks]])
        if x.shape != (len(tasks),len(COLUMNS)) or not np.isfinite(x).all():
            raise ValueError('Bad context matrix')
        return tasks, x.astype('f4')
