"""Explanatory simulation: an intention is sampled, never inferred from the winning policy."""
from collections import Counter,defaultdict
from datetime import datetime
from random import Random
from statistics import mean
from time import perf_counter
import json
from .task_resume_dev import ROOT,DATA,save,read,digest
from associative_memory.task_resume import plan

OUT=ROOT/'runs/task-resume-sim-20261214'
REPORT=ROOT/'benchmarks/reproduction/experiments/task-resume-sim-20261214.json'
SPEC=dict(seed=20261214,n=256,repeats=[1,3,5,10],p_preferred=.8,
          shift='Reverse the mapping after seven prior uses of each view.',
          regimes=['stable','shift','independent','hidden_view'],turns=10,
          wrong_cost=5,clarify_cost=1,
          assumptions='Two tasks and two workspace artifacts per user. Each past cycle uses both tasks once '
            'in random order. With probability .8 they align to a hidden preference. The next user choice '
            'is sampled independently conditional on the latent preference, not from empirical counts. '
            'This is a synthetic thought experiment, not a population estimate. No fitting.')


def generate():
    rng=Random(SPEC['seed'])
    profiles=read(DATA/'projects.json')
    public=[]
    hidden=[]
    for u in range(SPEC['n']):
        project=profiles[u%len(profiles)]
        activities=project['tasks']
        views=project['views']
        target=rng.randrange(2)
        usual=rng.randrange(2)
        noise=[rng.random() for _ in range(11)]
        order=[rng.randrange(2) for _ in range(10)]
        for regime in SPEC['regimes']:
            def preference(i):
                p=.5 if regime=='independent' else SPEC['p_preferred']
                return usual ^ int(regime=='shift' and i>=7) ^ int(noise[i]>=p)
            truth=activities[target ^ preference(10)][0]
            token=f'p{u:03d}-{regime}'
            hidden.append(dict(id=token,task=truth,regime=regime,user=u))
            events=[dict(project=project['project'],time=j,id=f's{j}',kind='register',
                         task=t[0],tool=t[2],config=t[3]) for j,t in enumerate(activities)]
            for i in range(10):
                for task in (order[i],1-order[i]):
                    j=len(events)
                    events.append(dict(project=project['project'],time=j,id=f'e{j}',kind='run',
                                       run_id=f'job{j}',status='ok',accepted=True,
                                       task=activities[task][0],view=views[task ^ preference(i)]))
            request=dict(project=project['project'],active_view=None if regime=='hidden_view' else views[target],
                         text='再帮我跑一轮。',intent='repeat',time=28)
            public.append(dict(id=token,events=events,request=request))
    return public,hidden


def act(events,q,name):
    if name in ('last','last_in_view','association','frequency','ask'):
        return plan(events,q,policy=name)[0].get('task')
    if name=='no_decay':
        return plan(events,q,policy='association',retention=1.)[0].get('task')
    if name=='recent':
        return plan(events,q,policy='association',retention=.75)[0].get('task')
    if name=='majority':
        valid=[r for r in events if r['kind']=='run' and r['view']==q['active_view']]
        counts=Counter(e['task'] for e in valid)
        if not counts:
            return None
        # Deterministic tie-break by recency, no abstention if a cue is visible.
        best=max(counts.values())
        return next(r['task'] for r in reversed(valid) if counts[r['task']]==best)
    raise ValueError(name)


def main():
    start=perf_counter()
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT/'protocol.json',SPEC)
    histories,intentions=generate()
    save(OUT/'events.json',histories)
    save(OUT/'hidden.json',intentions)
    outputs=[]
    for r in read(OUT/'events.json'):
        for step in SPEC['repeats']:
            past=r['events'][:2+step*2]
            for m in ('last','last_in_view','majority','association','no_decay','recent','frequency','ask'):
                outputs.append(dict(id=r['id'],step=step,method=m,proposal=act(past,r['request'],m)))
    save(OUT/'policy-actions.json',outputs)
    truth={r['id']:r for r in read(OUT/'hidden.json')}
    cells=defaultdict(Counter)
    for r in outputs:
        y=truth[r['id']]
        key=(y['regime'],str(r['step']),r['method'])
        cells[key]['clarify' if r['proposal'] is None else 'right' if r['proposal']==y['task'] else 'wrong']+=1
    data={}
    for (regime,step,method),v in cells.items():
        assert sum(v.values())==SPEC['n']
        record=dict(n=SPEC['n'],correct=v['right'],wrong=v['wrong'],ask=v['clarify'],
                    cost=(v['wrong']*SPEC['wrong_cost']+v['clarify']*SPEC['clarify_cost'])/SPEC['n'])
        data.setdefault(regime,{}).setdefault(step,{})[method]=record
    for k in SPEC['regimes']:
        print(k,{m:[data[k][str(n)][m]['correct'] for n in SPEC['repeats']]
                 for m in ('last','last_in_view','majority','association','recent')})
    result=dict(recorded=datetime.now().astimezone().isoformat(),seconds=perf_counter()-start,
                status='complete synthetic diagnostic only',protocol=SPEC,results=data,
                caveat='256 simulated users, reused across settings and checkpoints. The task definition supplies '
                'intent and typed events. Only task choice scored. A correct automatic choice differs from '
                'asking, not knowing, and a wrong execution. Variables are assumptions. No actual tools invoked.',
                api_cny=0,input_tokens=0,output_tokens=0,build_calls=0,model=None,
                artifacts={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(OUT.glob('*.json'))},
                code=digest(ROOT/'scripts/task_resume_sim.py'))
    if REPORT.exists():
        for k in ('recorded','seconds'):
            result[k]=read(REPORT)[k]
    save(REPORT,result)
    print(digest(REPORT))


if __name__=='__main__':
    main()
