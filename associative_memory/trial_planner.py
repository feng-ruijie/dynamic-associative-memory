"""Keep trial-induced repetitions separate from voluntary preference evidence."""
from dataclasses import dataclass
from . import task_resume
from .scope_memory import Edit, Event, vote
from .scoped_planner import ScopedPlanner, ScopedPlan, active_decision, recommend
from .session_recall import DAY


@dataclass(frozen=True)
class Review:
    suggestion: ScopedPlan
    withheld: tuple[str,...]
    reinstated: tuple[str,...]
    waiting: tuple[str,...]


def review(history,updates,request,*,offset_minutes=0,ask_on_expiry=True):
    """Replay update provenance at each accepted visit. Never alter the stored events."""
    history=list(history)
    updates=list(updates)
    current=recommend(history,updates,request,offset_minutes=offset_minutes)
    if current.reason not in ('habit','too_few_days','competing_habits'):
        return Review(current,(),(),())
    now=request['time']
    project=request['project']
    view=request['active_view']
    visible=[e for e in history if e['time']<now and e['project']==project]
    tasks,_,accepted=task_resume._replay(visible,project)
    pending={}
    released=set()
    eligible=[]
    for event in accepted:
        if event['task'] not in tasks or event.get('view')!=view:
            continue
        # Receipt at exactly the same tick as a change cannot be caused by that change.
        then=active_decision(updates,tasks,event['time'],view,offset_minutes=offset_minutes)
        reason=then.reason
        source=None
        if reason=='window':
            source=then.evidence[0]
            if then.target==event['task']:
                pending[source]=event['task']
        elif reason in ('unclear','invalid','target_unavailable'):
            # Do not let uncertain scope silently turn an observation into a preference.
            continue
        elif reason=='set':
            # Obey explicit preferences without treating their automatic repetitions
            # as evidence for a new independent habit after revocation.
            continue
        else:
            for key,target in pending.items():
                if target==event['task']:
                    released.add(key)
            pending.clear()
        day=(event['time']+offset_minutes*60000)//DAY
        eligible.append((Event('visit/'+event['id'],day+1,view,event['task'],Edit('use')),source))
    held=tuple(e.id for e,key in eligible if key and key not in released)
    credited=tuple(e.id for e,key in eligible if key in released)
    waiting=tuple(pending)
    fallback,_=task_resume.plan(visible,request,policy='ask')
    if waiting and ask_on_expiry:
        return Review(ScopedPlan(fallback,'confirm_after_trial',waiting,()),held,credited,waiting)
    decision=vote([e for e,key in eligible if not key or key in released],view)
    if decision.target is None:
        return Review(ScopedPlan(fallback,decision.reason,decision.evidence,()),held,credited,waiting)
    proposal,basis=task_resume.plan(visible,dict(request,task=decision.target),policy='ask')
    state=tuple(e['id'] for e in visible if e['task']==decision.target)
    return Review(ScopedPlan(proposal,decision.reason if proposal['action']!='clarify' else basis,
                             decision.evidence,state),held,credited,waiting)


class TrialAwarePlanner(ScopedPlanner):
    """Optional conservative mode for clients that can confirm independent follow-ups."""
    def inspect(self,request,*,ask_on_expiry=True):
        j=self.journal
        project=j._identity(request['project'])
        tick=j._tick(request['time'])
        if j.db.in_transaction:
            raise ValueError('Use a committed snapshot')
        with j.db:
            j.db.execute('BEGIN')
            history=j.history(project,before=tick)
            changes=[(key,t,view,task,Edit(op,region,days)) for key,t,view,task,op,region,days in
                j.db.execute('SELECT id,tick,view,target,op,region,days FROM scope_changes '
                'WHERE owner=? AND project=? AND tick<? ORDER BY tick,seq',(j.owner,project,tick))]
        return review(history,changes,request,offset_minutes=self.offset_minutes,ask_on_expiry=ask_on_expiry)

    def suggest(self,request):
        return self.inspect(request).suggestion
