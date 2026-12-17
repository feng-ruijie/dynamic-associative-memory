"""Three records can be adjacent through co-use without appearing in the same turn."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from random import Random
from .. import memory_path as graph
from .evidence import score_events


@dataclass(frozen=True)
class Materials:
    ids: dict
    evidence: tuple
    missing: str | None
    details: dict


def _links(snapshot,policy):
    seen=set()
    rows=[]
    for e in snapshot.links:
        left,right=e['source'],e['destination']
        if right not in snapshot.resources or left not in snapshot.resources and left not in snapshot.visible:
            continue
        marker=snapshot.day(e['time']),left,right
        if policy!='no_daily_cap' and marker in seen:
            continue
        seen.add(marker)
        rows.append(graph.Use(e['id'],e['time'],left,right))
    if policy=='permuted':
        # Rotate only edges in the same transition layer; never rotate evidence across projects.
        rng=Random(int.from_bytes(sha256(snapshot.project.encode()).digest()[:8],'big'))
        layers={}
        for i,row in enumerate(rows):
            role=snapshot.resources[row.destination]['role']
            layers.setdefault(role,[]).append(i)
        for group in layers.values():
            src=[rows[i].source for i in group]
            rng.shuffle(src)
            for i,a in zip(group,src,strict=True):
                e=rows[i]
                rows[i]=graph.Use(e.receipt,e.tick,a,e.destination)
    return rows


def retrieve(snapshot,task,request,policy,settings,similarity):
    if not task.roles:
        return Materials({},(),None,{})
    layers={k:sorted(ref for ref,e in snapshot.resources.items() if e['role']==k) for k in task.roles}
    events=_links(snapshot,policy)
    selected={}
    witnesses=[]
    details={}
    for role,ids in layers.items():
        if not ids:
            return Materials({},(),role,dict(reason='no_active_resource'))
    if policy in ('semantic','frequency','latest','no_link'):
        if policy in ('semantic','no_link'):
            score=score_events(request,list(snapshot.resources.values()),similarity)
        for role,ids in layers.items():
            if policy in ('semantic','no_link'):
                masses={k:score[snapshot.resources[k]['id']] for k in ids}
            elif policy=='frequency':
                masses=Counter(e.destination for e in events if e.destination in ids)
            else:
                masses={e.destination:e.tick+1 for e in events if e.destination in ids}
            order=sorted(ids,key=lambda k:(-masses.get(k,0.),k))
            selected[role]=order[0]
            witnesses.append(snapshot.resources[order[0]]['id'])
            details[role]=dict(masses)
        return Materials(selected,tuple(witnesses),None,details)
    rule={'binary':'binary','count':'count','decay':'decay','reinforced':'count',
          'adaptive':'adaptive','no_daily_cap':'decay','path_adaptive':'adaptive'}.get(policy,'decay')
    path=graph.retrieve(task.key,layers,events,before=request.time,rule=rule)
    details.update(rule=rule,weight=path.weight,alternative=path.runner_up,
                   chain=list(path.items),support=[list(v) for v in path.support])
    if path.missing:
        return Materials({},(),path.missing,details)
    selected=dict(zip(task.roles,path.items,strict=True))
    for item,proof in zip(path.items,path.support,strict=True):
        witnesses.extend((*proof,snapshot.resources[item]['id']))
    guard=policy in ('v1','no_scope','no_feedback_guard','no_local','no_context','no_semantic',
                      'permuted','no_daily_cap','path_adaptive','no_shift','matched_decay')
    if guard and not path.accepted(settings.path_minimum):
        return Materials(selected,tuple(witnesses),'path_confidence',details)
    # A lone observation of a competing route is not a durable agreement.
    if guard:
        for role,ids in zip(task.roles,path.support,strict=True):
            unique={snapshot.day(snapshot.by_id[k]['time']) for k in ids}
            if len(unique)<settings.days_required and len(layers[role])>1:
                return Materials(selected,tuple(witnesses),role,details)
    return Materials(selected,tuple(witnesses),None,details)
