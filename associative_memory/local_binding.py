"""Context-conditioned change points for repeated use of a workspace memory."""
from math import exp,log,isfinite
from collections import defaultdict
from .context_binding import _pairs, _segments, Binding
from .session_recall import DAY
from . import task_resume


def _branch(sequence, target, n, prior, start):
    """Fit a single possible change; replace only the likelihood of the selected branch."""
    pairs = [(key,t) for _,key,t in sequence]
    prefix = list(_segments(pairs,target,n,prior))
    suffix = list(_segments(reversed(pairs),target,n,prior))
    cuts = [i for i in range(1,len(sequence)) if sequence[i-1][0]!=sequence[i][0]]
    def dist(freq):
        return tuple((v+prior)/(sum(freq)+n*prior) for v in freq)
    original = prefix[-1][0]
    baseline = dist(prefix[-1][1])
    if not cuts:
        return original,baseline,[(start,0.,baseline)]
    pieces = [(prefix[i][0]+suffix[-1-i][0]-original+start-log(len(cuts)),1.,dist(suffix[-1-i][1]))
              for i in cuts]
    return original,baseline,pieces


def hypotheses(tasks, history, view, context, *, prior, collapse=True):
    """Collect segment evidence once; compare priors without replaying selections."""
    tasks = sorted(set(tasks))
    if not isfinite(prior) or prior<=0 or len(tasks)<2:
        raise ValueError('Need a valid prior and at least two choices')
    index = {task:i for i,task in enumerate(tasks)}
    seen = set()
    events = []
    last = -1
    for row in history:
        if row['time']<last:
            raise ValueError('Unordered observations')
        last = row['time']
        if row['task'] not in index:
            continue
        token = (row['time']//DAY,row['task'],row.get('view'),row.get('context'))
        if not collapse or token not in seen:
            events.append((token[0],row['id'],index[row['task']],token[2],token[3]))
            seen.add(token)
    options = []
    relevant = set()
    for kind in ('overall','view','context','joint'):
        target = _pairs(kind,view,context)
        if not target:
            continue
        stream = [(day,_pairs(kind,v,c),t) for day,_,t,v,c in events]
        hits = [i for i,(_,k,_) in enumerate(stream) if k==target]
        if kind!='overall':
            if not hits:
                continue
            relevant.update(hits)
        likelihood,baseline,global_shifts = _branch(stream,target,len(tasks),prior,0.)
        local = []
        if kind=='joint':
            # Within one branch, all other branches retain their original
            # integrated likelihood. Do not fit an independent model to each cell.
            for axis in (0,1):
                branch = [e for e in stream if e[1] and e[1][axis]==target[axis]]
                local.extend(_branch(branch,target,len(tasks),prior,-log(2.))[2])
        options.append((kind,likelihood,baseline,global_shifts,local))
    return tasks,options,tuple(events[i][1] for i in sorted(relevant)),len({e[0] for e in events})


def resolve(state, *, drift, local, threshold, use_joint=True):
    if not (0<=drift<1 and 0<=local<=1 and 0<threshold<=1):
        raise ValueError('Invalid change or acceptance threshold')
    tasks,options,evidence,days = state
    if not evidence:
        return Binding(None,{}, {},0.,(),days,'unseen')
    alternatives = []
    for kind,ll,base,shifts,branches in options:
        if kind=='joint' and not use_joint:
            continue
        alternatives.append((kind,ll+log(1.-drift),0.,base))
        for weight,pool,tag in ((1.-local if branches else 1.,shifts,'_shift'),
                                 (local if branches else 0.,branches,'_local')):
            if weight*drift>0:
                alternatives.extend((kind+tag,ll+log(weight*drift)+delta,change,p)
                                    for delta,change,p in pool)
    peak = max(row[1] for row in alternatives)
    norm = sum(exp(row[1]-peak) for row in alternatives)
    scores = dict.fromkeys(tasks,0.)
    contributions = defaultdict(float)
    shift = 0.
    for kind,z,change,dist in alternatives:
        w = exp(z-peak)/norm
        shift += w*change
        contributions[kind] += w
        for key,p in zip(tasks,dist,strict=True):
            scores[key] += w*p
    lead,second = sorted(tasks,key=scores.get,reverse=True)[:2]
    choice = lead if scores[lead]>=threshold and scores[lead]-scores[second]>1.e-10 else None
    return Binding(choice,scores,dict(contributions),shift,evidence,days,'associated' if choice else 'uncertain')


def bind(tasks,history,view,context,*,prior,drift,local,threshold,collapse=True,use_joint=True):
    state = hypotheses(tasks,history,view,context,prior=prior,collapse=collapse)
    return resolve(state,drift=drift,local=local,threshold=threshold,use_joint=use_joint)


def propose(events,request,**settings):
    """Exact state resolution is kept outside statistical context selection."""
    project = request['project']
    active = [e for e in events if e['project']==project and e['time']<request['time']]
    tasks,pin,h = task_resume._replay(active,project)
    fallback,_ = task_resume.plan(active,request,policy='ask')
    if request.get('task') is not None or pin or len(tasks)<=1:
        return fallback,None
    result = bind(tasks,h,request.get('active_view'),request.get('context'),**settings)
    if result.task is None:
        return fallback,result
    return task_resume.plan(active,dict(request,task=result.task),policy='ask')[0],result
