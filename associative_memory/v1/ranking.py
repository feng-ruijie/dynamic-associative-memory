"""Bind weak cues to verified activities. No ranking operation modifies the journal."""
from __future__ import annotations
from collections import Counter,defaultdict
from dataclasses import dataclass,field
from hashlib import sha256
from math import isfinite
from random import Random

from .. import local_binding, scoped_planner
from ..session_recall import DAY
from .evidence import named_task,score_events
from .request import Request

POLICIES=('latest','semantic','binary','frequency','count','decay','reinforced','adaptive','v1',
          'no_scope','no_feedback_guard','no_local','no_context','no_daily_cap','no_semantic',
          'no_abstain','permuted','path_adaptive','no_shift','no_link','matched_decay')


@dataclass(frozen=True)
class Settings:
    """The lexical/dense engines use different score ranges; margins are not probabilities."""
    retention: float = .8
    minimum: float = .55
    margin: float = .12
    path_minimum: float = .3
    days_required: int = 2
    confirm_after_trial: bool = True

    def __post_init__(self):
        if not all(isfinite(x) and 0<=x<=1 for x in (self.minimum,self.margin,self.path_minimum)):
            raise ValueError('Invalid threshold')
        if not (0.<self.retention<=1. and type(self.days_required) is int and self.days_required>=1):
            raise ValueError('Invalid retention or day count')
        if type(self.confirm_after_trial) is not bool:
            raise ValueError('Expected a boolean confirmation guard')


@dataclass(frozen=True)
class Selection:
    task: str | None
    reason: str
    order: tuple=()
    evidence: tuple=()
    details: dict=field(default_factory=dict)


def scope(snapshot,now,view):
    # An unresolved local conversation cannot invalidate another page's confirmed choices.
    changes=[r for r in snapshot.directives if r[4].op not in ('unclear','invalid')
             or r[2] in (view,'*')]
    return scoped_planner.active_decision(changes,snapshot.visible,now,view or '<unknown>',
                                          offset_minutes=snapshot.offset)


def same_place(row,q):
    return ((q.view is None or row.get('view')==q.view)
            and (q.context is None or row.get('context')==q.context))


def behavior(snapshot,q,*,protect=True):
    """Exclude uses explained by temporary overrides until a free choice confirms them."""
    history=[e for e in snapshot.uses if e['task'] in snapshot.visible]
    if not protect or not snapshot.directives:
        return history,{},()
    trial={}
    released=set()
    tagged=[]
    for row in history:
        view=row.get('view')
        point=scope(snapshot,row['time'],view)
        item=row['task']
        if point.reason=='window':
            update=point.evidence[0]
            task_key=(view,row.get('context'))
            if point.target==item:
                trial[task_key]=(update,item)
            tagged.append((row,update))
        elif point.reason in ('set','unclear','invalid','target_unavailable'):
            tagged.append((row,''))
        else:
            previous=trial.pop((view,row.get('context')),None)
            if previous and previous[1]==item:
                released.add((previous[0],view,row.get('context')))
            tagged.append((row,None))
    eligible=[]
    held=[]
    reinstated=[]
    for event,source in tagged:
        if source is None:
            eligible.append(event)
        elif (source,event.get('view'),event.get('context')) in released:
            eligible.append(event)
            reinstated.append(event['id'])
        else:
            held.append(event['id'])
    pending=tuple(sorted({value[0] for key,value in trial.items()
                 if q.view and key[0]==q.view and (q.context is None or q.context==key[1])}))
    return eligible,dict(withheld=held,reinstated=reinstated,pending=pending),pending


def distribution(raw,keys):
    total=sum(raw.values())
    return {k:float(raw.get(k,0.)/total if total else 0.) for k in keys}


def preferred(rows,q):
    matches=[]
    if q.view and q.context:
        matches=[r for r in rows if same_place(r,q)]
    if not matches and q.view:
        matches=[r for r in rows if r.get('view')==q.view]
    if not matches and q.context:
        matches=[r for r in rows if r.get('context')==q.context]
    return matches


def daily(rows,offset,collapse):
    if not collapse:
        return list(rows)
    unique={}
    for e in rows:
        unique[((e['time']+offset*60000)//DAY,e['task'])]=e
    return sorted(unique.values(),key=lambda r:r['time'])


def sustained_change(rows,offset):
    """Return a new leader only after a coherent run across distinct days.

    A burst of retries counts as one day. A mixed day cannot demonstrate a
    lasting change. This feature only revises conflicting older evidence.
    """
    daily_tasks=defaultdict(set)
    for e in rows:
        daily_tasks[(e['time']+offset*60000)//DAY].add(e['task'])
    ordered=[daily_tasks[k] for k in sorted(daily_tasks,reverse=True)]
    if len(ordered)<4 or len(ordered[0])!=1:
        return None,0
    new=next(iter(ordered[0]))
    length=0
    for group in ordered:
        if group!={new}:
            break
        length+=1
    older=Counter(next(iter(day)) for day in ordered[length:] if len(day)==1)
    previous=older.most_common(1)
    if length<2 or not previous or previous[0][0]==new or previous[0][1]<2:
        return None,length
    return new,length


def score_habits(snapshot,q,rows,keys,settings,policy):
    collapse=policy!='no_daily_cap'
    period=lambda e:(e['time']+snapshot.offset*60000)//DAY
    matched=preferred(rows,q)
    capped=daily(matched,snapshot.offset,collapse)
    by_day=sorted({period(e) for e in capped},reverse=True)
    ranks={day:i for i,day in enumerate(by_day)}
    counts=Counter(e['task'] for e in capped)
    recent=Counter()
    for e in capped:
        recent[e['task']]+=settings.retention**ranks[period(e)]
    vote=distribution(counts,keys)
    decay=distribution(recent,keys)
    best=distribution({k:1 for k in counts},keys)
    diagnostics=dict(matches=len(matched),independent_days=len(by_day),counts=dict(counts),
                     ordinary=vote,decayed=decay,seen=best)
    if policy in ('frequency','semantic','latest','binary','count','decay','matched_decay'):
        return matched,diagnostics,{}
    episodes=[dict(id=r['id'],time=r['time']+snapshot.offset*60000+DAY,
                   task=r['task'],view=r.get('view'),context=r.get('context')) for r in rows]
    pred=local_binding.bind(keys,episodes,q.view,q.context,prior=.5,drift=.01,
                       local=0. if policy=='no_local' else 1.,threshold=settings.minimum,collapse=collapse)
    diagnostics.update(projections=pred.projections,change_mass=pred.change,
                       binding=pred.masses,binding_evidence=list(pred.support))
    return matched,diagnostics,pred.masses


def select(snapshot,request,policy,settings,similarity):
    if policy not in POLICIES:
        raise ValueError('Unknown task policy')
    tasks=snapshot.visible
    q=request
    if q.task is not None:
        return Selection(q.task,'explicit') if q.task in tasks else Selection(None,'task_unavailable')
    if not tasks:
        return Selection(None,'no_tasks')
    named=named_task(q,tasks)
    if len(named)>1:
        return Selection(None,'multiple_names')
    if named:
        return Selection(named[0],'named')
    if snapshot.pin:
        return Selection(snapshot.pin,'pin',evidence=(snapshot.pin_id,))
    if policy!='no_scope':
        user=scope(snapshot,q.time,q.view)
        if user.reason in ('window','set','invalid','unclear','target_unavailable'):
            return Selection(user.target,user.reason,evidence=user.evidence)
    if len(tasks)==1:
        return Selection(next(iter(tasks)),'single')
    rows,provenance,pending=behavior(snapshot,q,protect=policy not in ('no_scope','no_feedback_guard'))
    if settings.confirm_after_trial and pending:
        return Selection(None,'confirm_after_trial',evidence=pending,details=provenance)
    if policy=='no_context':
        q=Request(**{**vars(q),'context':None})
    # The negative control must not change the semantic baseline's original observations.
    docs=[snapshot.by_id[t.sources[0]] for t in tasks.values()]+rows
    if policy=='permuted':
        seed=int.from_bytes(sha256(str((snapshot.project,len(rows))).encode()).digest()[:8],'big')
        labels=[(r.get('view'),r.get('context')) for r in rows]
        Random(seed).shuffle(labels)
        rows=[dict(r,view=v,context=c) for r,(v,c) in zip(rows,labels)]
    keys=tuple(sorted(tasks))
    similarities={} if policy=='no_semantic' else score_events(q,docs,similarity)
    semantic={k:0. for k in keys}
    for e in docs:
        t=e['task']
        semantic[t]=max(semantic[t],similarities.get(e['id'],0.))
    matched,details,posterior=score_habits(snapshot,q,rows,keys,settings,policy)
    details.update(provenance,similarity=semantic,similarity_kind=similarity.name)
    vote=details['ordinary']
    decay=details['decayed']
    latest={k:0 for k in keys}
    if rows:
        latest[rows[-1]['task']]=1
    forced=policy=='no_abstain'
    primary=policy in ('v1','no_scope','no_feedback_guard','no_local','no_context','no_daily_cap',
                       'no_semantic','no_abstain','permuted','path_adaptive','no_shift','no_link','matched_decay')
    if policy=='semantic':
        scores=semantic
    elif policy=='latest':
        scores=latest
    elif policy=='frequency':
        scores=distribution(Counter(e['task'] for e in rows),keys)
    elif policy=='binary':
        scores=details['seen']
    elif policy=='count':
        scores=vote
    elif policy in ('decay','matched_decay'):
        scores=decay
    elif policy=='reinforced':
        scores=posterior
    else:
        # Per-query gating: a stable joint history merits more weight than one
        # incidental co-occurrence. A clear text advantage can rescue a weak cue.
        strength=max(posterior.values(),default=0.)
        certain=min(1.,details['independent_days']/4.)
        recent_agrees=bool(decay and posterior and max(decay,key=decay.get)==max(posterior,key=posterior.get))
        blend=.35+.35*strength+.15*float(not recent_agrees)
        if not posterior:
            blend=0.
        evidence={k:blend*posterior.get(k,0.)+(1.-blend)*decay[k] for k in keys}
        new,length=sustained_change(matched,snapshot.offset)
        weight=0.
        if primary and policy!='no_shift' and new:
            weight=min(.75,length/(3.+length))
            evidence={k:(1.-weight)*value+weight*(k==new) for k,value in evidence.items()}
        details.update(shift_candidate=new,shift_days=length,shift_weight=weight)
        top,second=sorted(semantic.values(),reverse=True)[:2]
        text_weight=min(.85,max(0.,top-second)*2.5)*(1.-.45*certain)
        if not sum(evidence.values()):
            text_weight=1.
        semantic_mass=distribution({k:max(0.,v-min(semantic.values()))**2 for k,v in semantic.items()},keys)
        scores={k:(1.-text_weight)*evidence[k]+text_weight*semantic_mass[k] for k in keys}
        remaining=(1.-text_weight)*(1.-weight)
        details.update(weights={'semantic':text_weight,'binding':remaining*blend,
                         'recent_pair':remaining*(1.-blend),'shift':(1.-text_weight)*weight})
    scores={k:float(scores.get(k,0.)) for k in keys}
    order=tuple(sorted(scores.items(),key=lambda p:(-p[1],-semantic[p[0]],p[0])))
    leader,value=order[0]
    edge=value-order[1][1]
    related=[e for e in matched if e['task']==leader]
    if not related:
        related=[e for e in rows if e['task']==leader]
    ids=tuple(e['id'] for e in related)
    details['margin']=edge
    if not forced:
        if not any(scores.values()):
            return Selection(None,'no_evidence',order,ids,details)
        if primary or policy=='reinforced':
            uncertain=value<settings.minimum or edge<settings.margin
            insufficient=details['independent_days']<settings.days_required
            if not matched and (max(semantic.values())-min(semantic.values())<.18 or
                                max(semantic.values())-sorted(semantic.values())[-2]<.12):
                return Selection(None,'no_evidence',order,ids,details)
            if insufficient and not (semantic[leader]>.60 and edge>.35):
                return Selection(None,'sparse_history',order,ids,details)
            if uncertain:
                return Selection(None,'competing_evidence',order,ids,details)
        elif edge<1e-9 and (semantic[leader]-semantic[order[1][0]])<.05:
            return Selection(None,'tie',order,ids,details)
    return Selection(leader,'associated',order,ids,details)
