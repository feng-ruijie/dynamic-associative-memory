"""Strict-prefix timing of acknowledgements; an unknown end is not a failure."""
from dataclasses import dataclass
from math import log1p, exp
from collections import defaultdict
import numpy as np

from .session_context import _age, _scale
from .session_recall import DAY


@dataclass(frozen=True)
class Activity:
    start: int
    task: str
    channel: str
    end: int | None


STATUS = ('ack','pending','latest_pending','last_ack_age','last_ack_order','latest_ack',
          'time_open','finished_after_last_visit','last_duration','mean_duration','sd_duration',
          'earlier_finished','global_pending','global_last_age','global_last_visit_pending',
          'last_end_vs_start','latest_seen','following_start','ack_within_minute',
          'age_relative_duration','ack_fraction','ack_since_newest_start')
RESPONSE = ('ack_same_channel','first_review','first_api','first_comment','first_issue',
            'from_issue','from_review','from_comment','from_api','ack_review','ack_comment',
            'prior_reaction_gap','reaction_support','distance_to_typical','reaction_mean','matched_lag',
            'return_after_ack','this_channel_after_ack','after_ack_rate','near_ack_rank','prior_stream_reply',
            'response_recency','repeated_reactions','transfer','relative_affinity','start_specialty')


def category(channel):
    if 'review' in channel:
        return 'review'
    if 'comment' in channel:
        return 'comment'
    if 'issue' in channel:
        return 'issue'
    if 'api' in channel or 'steer' in channel:
        return 'api'
    return 'other'


def visible(events,now):
    if any(e.start >= now for e in events):
        raise ValueError('All visits must precede the request')
    if any(e.end is not None and e.end < e.start for e in events):
        raise ValueError('Acknowledgement before start')
    return [Activity(e.start,e.task,e.channel,e.end if e.end is not None and e.end<now else None)
            for e in events]


def direct(events, tasks, now):
    bins = defaultdict(list)
    completed = {}
    for e in events:
        bins[e.task].append(e)
        if e.end is not None:
            completed[e.task] = max(completed.get(e.task,-1),e.end)
    last = max(completed.values(),default=None)
    pending = sum(e.end is None for e in events)
    result = []
    for task in tasks:
        rows = bins[task]
        recent = rows[-1]
        prior = completed.get(task)
        finished = [e for e in rows if e.end is not None]
        began = [e.start for e in rows if e.end is None]
        mean, sd = _scale([_age(e.end-e.start) for e in finished])
        position = sum(t>prior for t in completed.values()) if prior is not None else None
        result.append([
            log1p(len(finished)),log1p(len(began)),float(recent.end is None),
            _age(now-prior) if prior is not None else -1.,1./(position+1) if position is not None else 0.,
            float(last is not None and prior==last),_age(now-began[0]) if began else -1.,
            float(prior is not None and prior>recent.start),
            _age(finished[-1].end-finished[-1].start) if finished else -1.,mean,sd,
            float(len(finished)>1),log1p(pending),_age(now-last) if last is not None else -1.,
            float(events[-1].end is None),
            (1. if prior>=recent.start else -1.)*_age(abs(prior-recent.start)) if prior is not None else 0.,
            float(recent.start==events[-1].start),log1p(sum(e.start>prior for e in events)) if prior is not None else -1.,
            float(prior is not None and now-prior<=60000),
            _age(now-recent.start)-mean if mean else 0.,len(finished)/len(rows),
            float(prior is not None and prior>events[-1].start)])
    return result


def associations(events, tasks, now, channel):
    """Estimate recurrent response timing and transitions from observable past events."""
    bins = defaultdict(list)
    reactions = defaultdict(list)
    first = {}
    for i,e in enumerate(events):
        first.setdefault(e.task,e.channel)
        # At each past decision expose only acknowledgements already observed then.
        available = [a for a in bins[e.task] if a.end is not None and a.end < e.start]
        if available:
            prior = max(available,key=lambda a:a.end)
            delay = _age(e.start-prior.end)
            reactions[e.task].append((i,delay,prior.channel,e.channel))
        bins[e.task].append(e)
    total = len(events)
    result = []
    for task in tasks:
        rows = bins[task]
        latest = rows[-1]
        completed = [r for r in rows if r.end is not None]
        ack = max(completed,key=lambda a:a.end,default=None)
        kind = category(latest.channel)
        initial = category(first[task])
        gap = _age(now-ack.end) if ack else -1.
        local = reactions[task]
        matched = [lag for _,lag,_,c in local if c==channel]
        typical = sum(matched)/len(matched) if matched else -1.
        def kernel(lag):
            return exp(-abs(lag-gap)) if ack else 0.
        feedback = sum(kernel(lag)*.95**(total-1-i) for i,lag,_,c in local if c==channel)
        after = [r for r in local if ack and r[2]==ack.channel]
        global_matches = [kernel(lag) for seq in reactions.values() for _,lag,c1,c2 in seq
                          if ack and c1==ack.channel and c2==channel]
        transfers = sum(global_matches)/(1.+len(global_matches))
        result.append([
            float(bool(ack and ack.channel==channel)),
            *[float(initial==k) for k in ('review','api','comment','issue')],
            *[float(kind==k) for k in ('issue','review','comment','api')],
            float(bool(ack and category(ack.channel)=='review')),
            float(bool(ack and category(ack.channel)=='comment')),
            local[-1][1] if local else -1.,log1p(len(matched)),
            abs(typical-gap) if ack and matched else -1.,typical,log1p(feedback),
            log1p(len(after)),log1p(sum(r[3]==channel for r in after)),
            (sum(r[3]==channel for r in after)+.5)/(1.+len(after)),
            max((kernel(t) for t in matched),default=0.),
            log1p(sum(r[2]==r[3] for r in local)),
            .95**(total-1-local[-1][0]) if local else 0.,
            len(local)/len(rows),transfers,(feedback+.3*transfers)/(len(matched)+1.),
            float(first[task]==channel)])
    return result


def describe(history, tasks, now, channel, *, permutation=None):
    events = visible(history,now)
    if not tasks or set(tasks)!={e.task for e in events}:
        raise ValueError('Missing task history')
    base = direct(events,tasks,now)
    if permutation is not None:
        if sorted(permutation)!=list(range(len(events))):
            raise ValueError('Invalid association permutation')
        events = [Activity(e.start,events[i].task,e.channel,e.end) for e,i in zip(events,permutation)]
    x = np.column_stack((base,associations(events,tasks,now,channel)))
    if x.shape != (len(tasks),len(STATUS+RESPONSE)) or not np.isfinite(x).all():
        raise ValueError('Invalid feedback features')
    return x.astype('f4')
