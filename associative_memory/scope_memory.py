"""Explicit defaults, temporary windows and repeated habits have different lifetimes.

A scope decision is a hint to a planner. It never runs a task or edits its arguments.
"""
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Edit:
    op: str
    scope: str = 'none'
    days: int = 0

    def __post_init__(self):
        scoped = self.op in ('set','window','clear')
        if self.op not in ('use','set','window','clear','once','ignore','unclear','invalid'):
            raise ValueError('Unsupported scope operation')
        if self.scope not in (('page','project') if scoped else ('none',)):
            raise ValueError('Invalid scope')
        if type(self.days) is not int or (self.days<1 if self.op=='window' else self.days!=0):
            raise ValueError('Invalid duration')


@dataclass(frozen=True)
class Event:
    id: str
    day: int
    view: str
    target: str | None
    effect: Edit

    def __post_init__(self):
        if not self.id or type(self.day) is not int or self.day<0 or not self.view:
            raise ValueError('Need an event, day and view')
        if self.effect.op in ('use','set','window') and not self.target:
            raise ValueError('Missing target')


@dataclass(frozen=True)
class Choice:
    target: str | None
    reason: str
    evidence: tuple[str,...]


def vote(events, view, *, decay=.8, min_share=.6, minimum=2):
    if not 0 < decay <= 1 or not .5<=min_share<=1 or minimum<1:
        raise ValueError('Invalid habit parameters')
    daily = {}
    for e in events:
        if e.view==view and e.target is not None:
            daily[e.day,e.target] = e
    counts = Counter()
    days = sorted({d for d,t in daily},reverse=True)
    ranks = {day:i for i,day in enumerate(days)}
    for (day,t) in daily:
        counts[t] += decay**ranks[day]
    top = counts.most_common(2)
    evidence = tuple(e.id for e in sorted(daily.values(),key=lambda e:e.day))
    if not top or len(days)<minimum:
        return Choice(None,'too_few_days',evidence)
    if (len(top)>1 and top[0][1]-top[1][1]<1e-9) or top[0][1]<min_share*sum(counts.values()):
        return Choice(None,'competing_habits',evidence)
    return Choice(top[0][0],'habit',evidence)


def resolve(events, roster, *, day, view, explicit=None, use_windows=True, separate_pages=True,
            teach_exceptions=False, decay=.8, min_share=.6):
    """Apply the strict day cutoff before any replay. Input order breaks ties within each prior day."""
    roster = set(roster)
    if type(day) is not int or day<0 or not view or not roster:
        raise ValueError('Invalid decision context')
    if explicit is not None:
        return Choice(explicit if explicit in roster else None,'explicit',())
    default = {}
    windows = {}
    log = []
    seen = set()
    barrier = None
    prior = -1
    for e in events:
        if e.day>=day:
            continue
        if e.day<prior or e.id in seen:
            raise ValueError('Out-of-order or duplicate event')
        prior=e.day
        seen.add(e.id)
        op = e.effect.op
        if op in ('invalid','unclear'):
            barrier = e
            continue
        if op in ('use','once','ignore'):
            if (op=='use' or teach_exceptions and op=='once') and e.target in roster:
                log.append(e)
            continue
        key = e.view if separate_pages and e.effect.scope=='page' else None
        if op=='window' and use_windows:
            windows.setdefault(key,[]).append(e)
            continue
        # A permanent revision or revocation supersedes older overlays at that scope.
        windows.pop(key,None)
        default[key] = e if op!='clear' else None
        if barrier and (key is None or key==barrier.view):
            barrier = None
    if barrier is not None:
        return Choice(None,barrier.effect.op,(barrier.id,))
    for key in ((view,None) if separate_pages else (None,)):
        active = next((w for w in reversed(windows.get(key,[])) if day<w.day+w.effect.days),None)
        winner = active or default.get(key)
        if winner:
            if winner.target not in roster:
                return Choice(None,'target_unavailable',(winner.id,))
            return Choice(winner.target,winner.effect.op,(winner.id,))
    return vote(log,view,decay=decay,min_share=min_share)
