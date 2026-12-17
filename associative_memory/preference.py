"""Predict the next task from observed workspace–task co-use.

One small Bayesian filter per candidate set models changes in the task usually
associated with a context. No hidden labels, external I/O or job execution.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import isfinite

from .task_resume import _replay,plan


@dataclass(frozen=True)
class Forecast:
    probabilities: dict[str,float]
    observations: int
    basis: str

    def choose(self, *, wrong_cost, clarify_cost):
        """Minimize expected cost. Exact ties and no signal require clarification."""
        if not (isfinite(wrong_cost) and isfinite(clarify_cost) and wrong_cost>0 and clarify_cost>=0):
            raise ValueError('Invalid action cost')
        if not self.probabilities:
            return None
        order=sorted(self.probabilities,key=lambda k:(-self.probabilities[k],k))
        p=self.probabilities[order[0]]
        if len(order)>1 and abs(p-self.probabilities[order[1]])<1.e-10:
            return None
        if len(order)>1 and (1.-p)*wrong_cost>=clarify_cost:
            return None
        return order[0]


class PreferenceFilter:
    """Average over both stable and volatile hypotheses about the user's routine."""
    def __init__(self, candidates):
        self.tasks=tuple(sorted(set(candidates)))
        if len(self.tasks)<2:
            raise ValueError('Need multiple alternatives')
        self.n=len(self.tasks)
        self.settings=tuple(product((0.,.03,.12,.3),(.0,.35,.6,.85)))
        self.joint=[[1./(len(self.settings)*self.n)]*self.n for _ in self.settings]
        self.observations=0

    def _transition(self,weights,switch):
        total=sum(weights)
        return [(1-switch)*w + switch*(total-w)/(self.n-1) for w in weights]

    def observe(self,task):
        if task not in self.tasks:
            raise ValueError('Task belongs to a different workspace')
        new=[]
        for row,(switch,signal) in zip(self.joint,self.settings,strict=True):
            prior=self._transition(row,switch)
            new.append([p*((1-signal)/self.n+signal*(task==t))
                        for p,t in zip(prior,self.tasks,strict=True)])
        z=sum(map(sum,new))
        self.joint=[[w/z for w in row] for row in new]
        self.observations+=1

    def predict(self):
        result={t:0. for t in self.tasks}
        for row,(switch,signal) in zip(self.joint,self.settings,strict=True):
            prior=self._transition(row,switch)
            noise=sum(prior)*(1-signal)/self.n
            for task,p in zip(self.tasks,prior,strict=True):
                result[task]+=noise+signal*p
        return Forecast(result,self.observations,'context_history')


def forecast(events, request):
    """Use the active artifact to find the task even for a content-free utterance."""
    tasks,pinned,past=_replay([r for r in events if r['time']<request['time']],request['project'])
    explicit=request.get('task')
    priority=explicit if explicit is not None else pinned
    if priority is not None:
        return Forecast({priority:1.} if priority in tasks else {},0,'explicit')
    if len(tasks)<2:
        return Forecast({t:1. for t in tasks},0,'single_or_empty')
    model=PreferenceFilter(tasks)
    view=request.get('active_view')
    for e in past:
        if view and e.get('view')==view and e['task'] in tasks:
            model.observe(e['task'])
    return model.predict()


def propose(events,request,*,wrong_cost,clarify_cost):
    events=list(events)
    pred=forecast(events,request)
    choice=pred.choose(wrong_cost=wrong_cost,clarify_cost=clarify_cost)
    if choice is not None:
        action,_=plan(events,dict(request,task=choice),policy='ask')
    elif pred.basis=='explicit':
        action,_=plan(events,request,policy='ask')
    else:
        remaining=sorted(pred.probabilities,key=lambda t:(-pred.probabilities[t],t))
        action=dict(action='clarify',options=remaining)
    return action,pred
