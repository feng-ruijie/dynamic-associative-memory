"""Learn how workspace cues recur with tasks. No access to a future task ID."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import exp, log1p, sqrt, isfinite
import numpy as np

DAY=86_400_000
CONTENT=('newest','position','age','close','same_day','text','best','recent_match','exact',
         'best_hit','view','nearest_view','recent_short','recent_ambiguous')
FREQUENCY=('count','local_rate','decayed','bursts','distinct_days','effective')
BINDING=('cue_mass','cue_lift','cue_fraction','cue_decay','walk','word_support','follow',
         'resume','same_as_last','repeat_cue','view_lift','token_pairs','relative_interval',
         'continuity','alternation')
ALL=CONTENT+FREQUENCY+BINDING


@dataclass(frozen=True)
class Visit:
    when: int
    task: str
    channel: str
    tokens: tuple

    def __post_init__(self):
        if not self.task or not self.channel or not isinstance(self.when,int):
            raise ValueError('Incomplete visit')


def _gap(ms):
    return 0 if ms<60000 else 1 if ms<300000 else 2 if ms<3600000 else 3 if ms<DAY else 4


class SessionRecall:
    """Online, isolated state for one (owner, project). Time is milliseconds.

    Only append actual actions observed after a decision. Never learn from
    predictions or use target labels to decide which history to record.
    """
    def __init__(self, *, max_history=128, max_tasks=10, days=30):
        if min(max_history,max_tasks,days)<1:
            raise ValueError('Invalid window')
        self.max_history=max_history
        self.max_tasks=max_tasks
        self.window=days*DAY
        self.events=[]

    def observe(self, event):
        if self.events and self.events[-1].when>event.when:
            raise ValueError('Out of order')
        self.events.append(event)
        self.events=self.events[-self.max_history:]

    def visible(self, now):
        if self.events and now<=self.events[-1].when:
            raise ValueError('Evaluate a timestamp group before observing it')
        entries=[e for e in self.events if now-e.when<=self.window]
        roster=list(dict.fromkeys(e.task for e in reversed(entries)))[:self.max_tasks]
        chosen=set(roster)
        return roster,[e for e in entries if e.task in chosen]

    def features(self, now, channel, tokens, *, permutation=None):
        tasks,h=self.visible(now)
        if not tasks:
            return {}
        n=len(h)
        q=set(tokens)
        previous=h[-1]
        elapsed=now-previous.when
        gap=_gap(elapsed)
        current=[e.task for e in h]
        buckets=defaultdict(list)
        for j,e in enumerate(h):
            buckets[e.task].append(j)
        sets=[set(e.tokens) for e in h]
        similarity=[len(q&s)/sqrt(max(1,len(q)*len(s))) for s in sets]
        closest=max(similarity)
        broad=len(tokens)<=10
        decays=[.96**(n-j-1) for j in range(n)]
        base={}
        for task in tasks:
            hits=buckets[task]
            last=hits[-1]
            prior=h[last]
            age=now-prior.when
            newest=float(prior.when==previous.when)
            best=max(hits,key=lambda j:(similarity[j],j))
            base[task]=dict(
                newest=newest,position=1./(1+n-1-last),
                age=-log1p(age/60000),close=exp(-age/300000),same_day=float(age<=DAY),
                text=similarity[last],best=similarity[best],
                recent_match=max(similarity[j]*decays[j] for j in hits),
                exact=float(any(h[j].tokens==tuple(tokens) for j in hits)),
                best_hit=float(similarity[best]==closest and closest>0),
                view=float(prior.channel==channel),nearest_view=float(h[best].channel==channel),
                recent_short=newest*broad,recent_ambiguous=newest*(1.-closest),
                count=log1p(len(hits)),local_rate=len(hits)/n,decayed=sum(decays[j] for j in hits),
                bursts=log1p(sum(h[j].when>=now-3600000 for j in hits)),
                distinct_days=log1p(len({h[j].when//DAY for j in hits})),
                effective=log1p(sum(exp(-(now-h[j].when)/DAY) for j in hits)))
        # Rewire only the associative path. Direct text, timestamps, global
        # frequency and recency above remain unchanged for every candidate.
        if permutation is not None:
            permutation=list(permutation)
            if sorted(permutation)!=list(range(n)):
                raise ValueError('A permutation must keep every event exactly once')
            current=[current[j] for j in permutation]
        recent=current[-1]
        cue_total=0.
        cue=Counter()
        cue_recency=Counter()
        affinity=Counter()
        lexical=defaultdict(Counter)
        transitions=Counter()
        matching_gap=Counter()
        periods=defaultdict(list)
        last_visit={}
        returning=Counter()
        rolling=Counter()
        nocc=Counter(current)
        selected=[s&q for s in sets]
        df=Counter(k for ks in selected for k in ks)
        idf={k:log1p(n/f) for k,f in df.items()}
        for j,(task,event) in enumerate(zip(current,h,strict=True)):
            w=decays[j]
            same=event.channel==channel
            if same:
                cue_total+=1
                cue[task]+=1
                cue_recency[task]+=w
            if task in last_visit:
                periods[task].append(log1p((event.when-last_visit[task])/60000))
            last_visit[task]=event.when
            for k in selected[j]:
                lexical[task][k]+=w
            affinity[task]+=w*similarity[j]**2
            # Do not invent a transition between simultaneous requests.
            if j==0 or event.when==h[j-1].when:
                continue
            src=current[j-1]
            if src==recent:
                transitions[task]+=w
                if same:
                    returning[task]+=w
                if _gap(event.when-h[j-1].when)==gap:
                    matching_gap[task]+=w
            if src==task:
                rolling[task]+=w
        for task,d in base.items():
            observed=cue[task]
            expected=cue_total*nocc[task]/n
            keys=lexical[task]
            # Different matched terms are independent routes to the same task.
            # An isolated high-frequency term cannot contribute a pair vote.
            mass=[idf[k]*min(1.,v) for k,v in sorted(keys.items())]
            paired=max(0.,sum(mass)**2-sum(x*x for x in mass))
            age=log1p((now-last_visit[task])/60000)
            typical=sum(periods[task])/max(1,len(periods[task]))
            d.update(cue_mass=log1p(observed),cue_fraction=observed/nocc[task],
                     cue_lift=(observed-expected)/sqrt(1+expected),cue_decay=cue_recency[task],
                     walk=log1p(affinity[task]),word_support=sum(idf[k]*log1p(x) for k,x in keys.items()),
                     follow=log1p(transitions[task]),resume=log1p(matching_gap[task]),
                     same_as_last=float(task==recent),repeat_cue=log1p(returning[task]),
                     view_lift=cue_recency[task]/sqrt(nocc[task]),token_pairs=sqrt(paired),
                     relative_interval=-abs(typical-age) if periods[task] else 0.,
                     continuity=rolling[task]/nocc[task],
                     alternation=float(n>1 and current[-2]==task and recent!=task))
        return base


def matrix(rows):
    return np.array([[v[k] for k in ALL] for v in rows.values()],dtype=float)


def probabilities(rows,head):
    if not rows:
        return {}
    values=matrix(rows)
    scales=np.array(head['scale'])
    coefficients=np.array(head['coef'])
    if scales.shape!=(len(ALL),) or coefficients.shape!=scales.shape or not np.isfinite(values).all():
        raise ValueError('Invalid scorer inputs')
    if not np.isfinite(scales).all() or not np.isfinite(coefficients).all() or np.any(scales<=0):
        raise ValueError('Invalid scorer parameters')
    z=(values/scales)@coefficients
    y=np.exp(z-z.max())
    return dict(zip(rows,(y/y.sum()).tolist()))
