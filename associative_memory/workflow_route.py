"""Hierarchical retrieval of past actions using a posterior over prior workflows."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import exp, log1p
import numpy as np
if __package__:
    from .workflow_rank import WorkflowMemory, overlap, words
else:
    from workflow_rank import WorkflowMemory, overlap, words


GROUP=('episode','request','joint','tool','lexical','tool_terms')
DESCRIPTORS=('tool','joint','request','lexical','function','schema','exact_token','cue_excess')
LINKS=('count','step_link','cue_margin','last_access','access_mass','first_access','first_in_turn')


def normalize(values,fields):
    x=np.array([[row[f] for f in fields] for row in values],dtype=float)
    return (x-x.mean(axis=0))/np.maximum(x.std(axis=0),.01)


def probs(values,weights):
    if not weights:
        return np.full(len(values),1./len(values))
    score=normalize(values,list(weights))@np.asarray(list(weights.values()))
    y=np.exp(score-score.max())
    return y/y.sum()


@dataclass
class Episode:
    context: dict
    actions: dict


def episodes(memory: WorkflowMemory,query,scores):
    direct,uses,cues,tokens=memory._decode(query,scores)
    output=[]
    bygroup=defaultdict(list)
    for u in uses:
        bygroup[u.episode].append(u)
    for i,group in enumerate(memory.episodes):
        bucket=bygroup[i]
        members=defaultdict(list)
        order={}
        for u in bucket:
            members[u.tool].append(u)
            order.setdefault(u.step,[]).append(u.tool)
        values={}
        peak=max(u.message for u in bucket)
        for tool,events in members.items():
            fwords=set(words(tool))
            presence=set(e.step for e in events)
            # A single broad turn can trigger multiple actions. Split that
            # turn's activation, then accumulate independent past uses.
            mass=sum(exp((e.message-peak)/.06)/len(order[e.step]) for e in events)
            step_link=sum(exp((e.message-peak)/.06)*(.75**(len(group)-1-e.step))/
                          len(order[e.step]) for e in events)
            competitors=[u.message for u in bucket if u.step not in presence]
            values[tool]=dict(
                tool=direct[tool],joint=max(u.combined for u in events),
                request=max(u.message for u in events),lexical=max(u.lexical for u in events),
                function=overlap(tokens,tool),schema=max(u.fields for u in events),
                exact_token=len(tokens & fwords)/max(1,len(fwords)),
                cue_excess=max(u.combined-u.message for u in events),
                count=log1p(len(presence)),step_link=step_link,access_mass=mass,
                cue_margin=max(u.message for u in events)-max(competitors,default=peak),
                last_access=.75**(len(group)-1-max(presence)),
                first_access=1/(1+min(presence)),
                first_in_turn=sum(order[e.step][0]==tool for e in events)/len(events))
        desc=dict(episode=cues[i][1],request=cues[i][0],joint=max(v['joint'] for v in values.values()),
                  tool=max(v['tool'] for v in values.values()),lexical=max(overlap(tokens,t) for t,a in group),
                  tool_terms=max(v['function'] for v in values.values()))
        output.append(Episode(desc,values))
    return output


def route(groups,group_weights,tool_weights,*,shuffle=None):
    """Each workflow has a finite vote budget. Marginalize repeated tools across groups."""
    p=probs([g.context for g in groups],group_weights)
    allocation=defaultdict(float)
    if shuffle is not None:
        from random import Random
        rng=Random(shuffle)
        rng.shuffle(p)
    for pi,group in zip(p,groups,strict=True):
        actions=group.actions
        identity=list(actions)
        local=probs(list(actions.values()),tool_weights)
        for m,pr in zip(identity,local,strict=True):
            allocation[m]+=float(pi*pr)
    if not np.isclose(sum(allocation.values()),1.):
        raise ValueError('Lost workflow activation')
    return sorted(allocation.items(),key=lambda item:(-round(item[1],12),item[0]))
