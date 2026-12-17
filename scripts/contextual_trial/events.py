"""Use feedback from session-level displays as evidence for within-session expansion."""
from collections import Counter, defaultdict
from math import sqrt
if __package__:
    from . import ranking
    from .common import question
    from associative_memory.contextual_usage import Selection
    from associative_memory.feedback_attribution import Attribution,keywords
else:
    import ranking
    from common import question
    from contextual_usage import Selection
    from attribution import Attribution,keywords


def attribute(train,turns):
    content={m:t['speaker']+': '+t['text'] for m,t in turns.items()}
    model=Attribution(content)
    keys={m:keywords(t['text']) for m,t in turns.items()}
    sessions=defaultdict(list)
    for m,t in turns.items():
        sessions[t['session']].append(m)
    events=defaultdict(list)
    for r in train:
        logs=r['logs']
        q=question(r['prompt'])
        terms=keywords(q)
        eid=str(r['id'])
        answer_hits=Counter()
        turn_hits=Counter()
        session_hits=Counter()
        for name,log in logs.items():
            if name.endswith('_dialog'):
                visible=[m for s in log['shown'] for m in sessions[s]]
                session_hits.update(log['shown'])
            else:
                visible=log['shown']
                turn_hits.update(visible)
                session_hits.update({turns[m]['session'] for m in visible})
            e=model.project(eid,q,visible,log['reply'],positive=log['score']==9)
            answer_hits.update({m:w for m,w in zip(e.shown,e.credits) if w})
        records=[m for s in session_hits for m in sessions[s]]
        importance={}
        for m in records:
            overlap=sum(model.idf[k] for k in sorted(terms & keys[m]))
            importance[m]=overlap/sqrt(8+len(keys[m]))
        # Choose a local center from all the turns of each discovered session.
        # Credits combine past agreement, positive responses and proximity.
        policies=defaultdict(dict)
        for s,n in session_hits.items():
            seq=sessions[s]
            for i,m in enumerate(seq):
                local=seq[max(0,i-2):i+3]
                anchor=max(importance[h] for h in local)
                agreement=sum(turn_hits[h] for h in local)
                answer=min(1.,answer_hits[m])
                central=(importance[m]+.55*anchor)*(1+.35*agreement)*sqrt(n)
                policies['session'][m]=central
                policies['hybrid'][m]=central+12*answer
                policies['response'][m]=answer*(1+.2*agreement)
                policies['neighbor'][m]=(1+importance[m])*max(answer_hits[h] for h in local)
        for name,weights in policies.items():
            best=sorted(weights,key=lambda m:(-weights[m],m))[:8]
            peak=weights[best[0]]
            ids=tuple(dict.fromkeys([*turn_hits,*best]))
            credits=tuple(weights[m]/peak if m in best and peak>0 else 0. for m in ids)
            events[name].append(Selection(eid,q,ids,credits))
    return events
