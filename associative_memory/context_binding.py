"""Posterior over which workspace cues predict a task and when routines changed."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import exp, isfinite, log

from . import task_resume
from .session_recall import DAY


@dataclass(frozen=True)
class Binding:
    task: str | None
    masses: dict[str,float]
    projections: dict[str,float]
    change: float
    support: tuple[str,...]
    epochs: int
    reason: str


def _pairs(projection, view, context):
    if projection=='overall':
        return ('*',)
    if projection=='view':
        return (view,) if view else None
    if projection=='context':
        return (context,) if context else None
    if projection=='joint':
        return (view,context) if view and context else None
    raise ValueError('Unknown context projection')


def _segments(sequence, target, size, prior):
    """Dirichlet integrated likelihood and query-specific mass after each prefix."""
    counts = defaultdict(lambda:[0]*size)
    total = defaultdict(int)
    score = 0.
    yield score, (0,)*size
    for key, task in sequence:
        score += log((counts[key][task]+prior)/(total[key]+size*prior))
        counts[key][task] += 1
        total[key] += 1
        yield score,tuple(counts[target])


def bind(tasks, history, active_view, context, *, prior, drift, threshold,
         projections=('overall','view','context','joint'), collapse=True):
    """Integrate stable routines and a possible shift at a past session boundary.

    Only accepted visits enter the likelihood. Multiple identical activations on
    one day can be collapsed so retries do not outweigh independent days.
    """
    tasks = tuple(sorted(set(tasks)))
    size = len(tasks)
    if size < 2 or not (0<threshold<=1 and 0<=drift<1 and prior>0 and isfinite(prior)):
        raise ValueError('Invalid settings or roster')
    allowed = {t:i for i,t in enumerate(tasks)}
    seen = set()
    events = []
    for r in history:
        if r['task'] not in allowed:
            continue
        day = r['time']//DAY
        marker = (day,r['task'],r.get('view'),r.get('context'))
        if not collapse or marker not in seen:
            events.append((day,r['id'],allowed[r['task']],r.get('view'),r.get('context')))
            seen.add(marker)
    n = len(events)
    cuts = [i for i in range(1,n) if events[i-1][0]!=events[i][0]]
    if any(a[0]>b[0] for a,b in zip(events,events[1:])):
        raise ValueError('History must be chronological')
    candidates = []
    evidence = set()
    for projection in projections:
        target = _pairs(projection,active_view,context)
        if target is None:
            continue
        sequence = [(_pairs(projection,v,c),t) for _,_,t,v,c in events]
        relevant = [i for i,(k,t) in enumerate(sequence) if k==target]
        if projection!='overall':
            if not relevant:
                continue
            evidence.update(relevant)
        forward = list(_segments(sequence,target,size,prior))
        backward = list(_segments(reversed(sequence),target,size,prior))
        def add(cut,probability):
            likelihood = forward[cut][0]+backward[n-cut][0]
            score = likelihood + log(probability)
            counts = backward[n-cut][1]
            distribution = [(count+prior)/(sum(counts)+size*prior) for count in counts]
            candidates.append((projection,cut,score,distribution))
        add(0,1.-drift if cuts else 1.)
        if drift and cuts:
            for i in cuts:
                add(i,drift/len(cuts))
    if not evidence or not candidates:
        return Binding(None,{}, {},0.,(),len(cuts)+int(n>0),'unseen')
    peak = max(row[2] for row in candidates)
    norm = sum(exp(r[2]-peak) for r in candidates)
    score = [0.]*size
    projection_mass = defaultdict(float)
    change = 0.
    for projection,cut,value,dist in candidates:
        mass = exp(value-peak)/norm
        projection_mass[projection] += mass
        change += mass*bool(cut)
        for i,p in enumerate(dist):
            score[i] += mass*p
    order = sorted(range(size),key=lambda i:-score[i])
    top,second = order[:2]
    task = tasks[top] if score[top] >= threshold and score[top]-score[second]>1.e-10 else None
    support = tuple(events[i][1] for i in sorted(evidence))
    return Binding(task,dict(zip(tasks,score)),dict(projection_mass),change,support,
                   len(cuts)+int(n>0),'associated' if task else 'uncertain')


def propose(events, request, **options):
    """Return an inert task-state proposal. The caller supplies a parsed intent."""
    project = request['project']
    visible = [e for e in events if e['project']==project and e['time']<request['time']]
    tasks,pinned,history = task_resume._replay(visible,project)
    fallback,_ = task_resume.plan(visible,request,policy='ask')
    if request.get('task') is not None or pinned or len(tasks)<2:
        return fallback,None
    trial = bind(tasks,history,request.get('active_view'),request.get('context'),**options)
    if trial.task is None:
        return fallback,trial
    return task_resume.plan(visible,dict(request,task=trial.task),policy='ask')[0],trial
