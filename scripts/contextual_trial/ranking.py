"""Precomputed linear-combination features; only past display logs drive updates."""
from collections import Counter,defaultdict
from dataclasses import replace
import random
if __package__:
    from .common import *
    from associative_memory.contextual_usage import ContextualUsage,Selection,combine
    from associative_memory.feedback_attribution import Attribution
else:
    from common import *
    from contextual_usage import ContextualUsage,Selection,combine
    from attribution import Attribution


def histories(train,turns):
    content={m:t['speaker']+': '+t['text'] for m,t in turns.items()}
    attribution=Attribution(content)
    sessions=defaultdict(list)
    for mid,t in turns.items():
        sessions[t['session']].append(mid)
    result=defaultdict(list)
    for row in train:
        q=question(row['prompt'])
        eid=str(row['id'])
        one=row['logs']['embedder']
        result['co_display'].append(Selection(eid,q,tuple(one['shown'])))
        result['confirmed'].append(attribution.project(eid,q,one['shown'],one['reply'],positive=one['score']==9))
        merged={}
        for name,v in row['logs'].items():
            exposed=v['shown']
            if name.endswith('_dialog'):
                exposed=[m for sid in exposed for m in sessions[sid]]
            event=attribution.project(eid,q,exposed,v['reply'],positive=v['score']==9)
            for m,c in zip(event.shown,event.credits,strict=True):
                if c>0 or not name.endswith('_dialog'):
                    merged[m]=max(merged.get(m,0.),c)
        # Contemporaneous policy views are one interaction, never extra clock steps.
        result['grounded'].append(Selection(eid,q,tuple(merged),tuple(merged.values())))
    return dict(result)


def snapshot(events,retention,seed=20261214):
    shuffled=[e.query for e in events]
    random.Random(seed).shuffle(shuffled)
    count=Counter(m for e in events for m in e.shown)
    peak=max(count.values(),default=1)
    return dict(paired=ContextualUsage(events,retention=retention),
                shuffled=ContextualUsage([replace(e,query=q) for e,q in zip(events,shuffled,strict=True)],
                                         retention=retention),
                frequency={m:n/peak for m,n in count.items()})


def votes(state,variant,base,positions):
    if variant=='static':
        return {},{}
    if variant=='frequency':
        return {m:state['frequency'][m] for m in base['direct'] if m in state['frequency']},{}
    paths=state[variant].paths(base['question'],base['seeds'],positions,5)
    return {m:combine(hops) for m,hops in paths.items()},paths


def weighted(base,positions,scores,bonus,gain):
    values=base['direct'].copy()
    for m,v in bonus.items():
        values[m]=float(scores[positions[m]])+gain*v
    for m,score in base['adj'].items():
        values[m]=max(values.get(m,0.),score)
    return sorted(values,key=lambda m:(-values[m],m))
