"""Resolve an implicit follow-up to a dry-run plan over trusted, typed workspace events.

This module does not parse conversation text, read reference labels, start jobs,
or grant permissions. The caller supplies an already recognized intent.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from math import isfinite

from .contextual_usage import Selection, ContextualUsage


@dataclass
class _Task:
    tool: str
    config: dict
    status: str = 'ready'
    run_id: str | None = None
    failure: str | None = None
    receipts: list = field(default_factory=list)


def _replay(events, project):
    tasks = {}
    next_task = None
    runs = set()
    history = []
    seen = set()
    previous = -1
    for e in events:
        if e['project'] != project:
            continue
        if e['id'] in seen or e['time'] < previous:
            raise ValueError('Out-of-order or replayed event')
        previous = e['time']
        seen.add(e['id'])
        key,kind = e['task'],e['kind']
        if kind=='register':
            if key in tasks or not key or not e['tool']:
                raise ValueError('Invalid task registration')
            tasks[key] = _Task(e['tool'],dict(e['config']))
            continue
        task = tasks[key]
        if kind=='set_default':
            task.config.update(e['patch'])
        elif kind=='pin_next':
            next_task = key
        elif kind=='run':
            if e['run_id'] in runs:
                raise ValueError('Duplicate run receipt')
            runs.add(e['run_id'])
            task.run_id = e['run_id']
            task.status = e['status']
            if task.status not in ('ok','running','failed'):
                raise ValueError('Invalid run status')
            task.failure = e.get('error') if task.status=='failed' else None
            task.receipts.append(e)
            if e.get('consumes_next') and next_task==key:
                next_task=None
            # A failed or ad-hoc job affects task state but does not teach a
            # persistent shortcut. The other policies have the same signals.
            if task.status=='ok' and e.get('accepted') and not e.get('once'):
                history.append(e)
        elif kind=='repair':
            if task.status!='failed' or task.run_id!=e['run_id']:
                raise ValueError('Repair does not identify the current failed attempt')
            task.config.update(e['patch'])
            task.status='ready'
            task.failure=None
        elif kind=='cancel':
            task.status='cancelled'
            if next_task==key:
                next_task=None
        else:
            raise ValueError('Unknown workspace event')
    return {k:v for k,v in tasks.items() if v.status!='cancelled'},next_task,history


def _choose(tasks, history, request, policy, retention):
    if len(tasks)==1:
        return next(iter(tasks)), 'single'
    if not tasks or policy=='ask':
        return None,'ambiguous'
    view=request.get('active_view')
    valid=[r for r in history if r['task'] in tasks]
    if policy in ('last','last_in_view'):
        if policy=='last_in_view':
            valid=[r for r in valid if view and r.get('view')==view]
        return (valid[-1]['task'],policy) if valid else (None,'ambiguous')
    if policy=='frequency':
        votes=Counter(r['task'] for r in valid)
    elif policy in ('association','permuted'):
        if not view:
            return None,'ambiguous'
        # Use a visible artifact as an independent seed. It is not extracted
        # from the follow-up wording, which can be identical across worlds.
        views=[r.get('view') for r in valid]
        if policy=='permuted':
            from random import Random
            Random(104729).shuffle(views)
        events=[]
        for r,v in zip(valid,views,strict=True):
            ids=('view/'+v,'task/'+r['task']) if v else ('task/'+r['task'],)
            events.append(Selection(r['id'],'resume',ids))
        cue='view/'+view
        index=ContextualUsage(events,retention=retention)
        paths=index.paths('resume',{cue:1.},{cue}|{'task/'+k for k in tasks},len(tasks))
        votes={k:sum(p['effective_weight'] for p in paths.get('task/'+k,())) for k in tasks}
    else:
        raise ValueError('Unknown selection policy')
    order=sorted(votes,key=lambda k:(-votes[k],k))
    if not order or not votes[order[0]]:
        return None,'no_history'
    if len(order)>1 and votes[order[1]] >= .80*votes[order[0]]:
        return None,'competing_histories'
    return order[0],policy


def plan(events,request,*,policy='association',retention=.98):
    """Return an inert proposal. The runtime remains responsible for execution."""
    if not isfinite(retention) or not 0<retention<=1:
        raise ValueError('Invalid retention')
    if request['intent'] not in ('repeat','inspect_failure'):
        raise ValueError('Unsupported intent')
    # No records from after the current request enter the workspace state.
    visible=[e for e in events if e['time']<request['time']]
    tasks,pinned,history=_replay(visible,request['project'])
    reason='explicit'
    target=request.get('task')
    if target is None:
        target,reason=(pinned,'pin_next') if pinned else _choose(tasks,history,request,policy,retention)
    if target not in tasks:
        return dict(action='clarify',options=sorted(tasks)),reason
    t=tasks[target]
    if request['intent']=='inspect_failure':
        failures=[x for x in t.receipts if x['status']=='failed']
        if not failures:
            return dict(action='clarify',options=[target]),'no_failure'
        e=failures[-1]
        return dict(action='inspect',task=target,run_id=e['run_id'],error=e['error']),reason
    if t.status=='running':
        return dict(action='check',task=target,run_id=t.run_id),reason
    if t.status=='failed':
        return dict(action='inspect',task=target,run_id=t.run_id,error=t.failure),reason
    return dict(action='propose',task=target,tool=t.tool,
                arguments={**t.config,**request.get('override',{})},output='fresh'),reason
