"""A fresh stress test with uneven event counts, realistic lapses and hidden regime changes."""
from hashlib import sha256
from random import Random
from itertools import product
from pathlib import Path
from time import perf_counter
import gzip, json
from associative_memory import episode_change, context_binding, task_resume, session_recall, contextual_usage
from .fit import RUN, DAY, read, sha, save, now

OUT = RUN/'change'
N = 960
SEED = 98761273
REGIMES = ('steady','lapse','burst','global','branch','isolated','unrelated')
POLICY = dict(prior=.5,drift=.01,noise=.01,threshold=.55)


def identity(seed,name):
    return sha256(f'{seed}.{name}'.encode()).hexdigest()[:20]


def sample(seed,regime):
    rng = Random(seed)
    size = rng.choice([2,3,3,4])
    tasks = rng.sample(list('abcdefghi'),size)
    views = list(range(size))
    tags = list(range(3))
    view = rng.choice(views)
    tag = rng.choice(tags)
    old = rng.randint(6,16)
    tail = rng.choice([1,2,3,4,6])
    reliability = rng.uniform(.74,.97)
    pattern = rng.choice(['view','pair','pair','random'])
    primary = {(a,b):rng.randrange(size) for a,b in product(views,tags)}
    def base(i,j):
        if pattern=='view':
            return i
        if pattern=='pair':
            return (i+j)%size
        return primary[i,j]
    history = []
    step = rng.randint(1,size-1)
    def switches(a,b):
        return (regime=='global' or (regime=='branch' and b==tag)
                or (regime=='isolated' and (a,b)==(view,tag)))
    for day in range(1,old+tail+1):
        pairs = list(product(views,tags))
        rng.shuffle(pairs)
        length = rng.randint(max(2,len(pairs)//2),len(pairs))
        for a,b in pairs[:length]:
            k = base(a,b)
            in_scope = regime=='lapse' or regime=='burst' and b==tag
            if day>old and switches(a,b):
                k = (k+step)%size
            if regime=='unrelated' or (day>old and in_scope) or rng.random()>reliability:
                k = rng.randrange(size)
            visits = rng.choice([1,2,5]) if day>old and regime=='burst' else 1
            for _ in range(visits):
                history.append([day,tasks[k],str(a),str(b)])
    desired = (base(view,tag)+step*int(switches(view,tag)))%size
    key = identity(seed,regime)
    observed = dict(id=key,tasks=sorted(tasks),history=history,view=str(view),context=str(tag))
    truth = dict(id=key,profile=seed,regime=regime,tail=tail,prior_days=old,pattern=pattern,
                 choices=size,task=None if regime=='unrelated' else tasks[desired])
    return observed,truth


def build():
    OUT.mkdir(exist_ok=True)
    start = perf_counter()
    labels,visible = [],[]
    for seed in range(SEED,SEED+N):
        for s in REGIMES:
            events,truth = sample(seed,s)
            labels.append(truth)
            visible.append(events)
    assert len({r['id'] for r in visible})==len(labels)
    Random(SEED+101).shuffle(visible)
    save(OUT/'labels.json',labels)
    with gzip.open(OUT/'events.gz','xt',encoding='utf8',compresslevel=5) as f:
        for example in visible:
            f.write(json.dumps(example,separators=(',',':'))+'\n')
    controls = ('before','transient','fixed','count','last','ask')
    modules = [episode_change,context_binding,task_resume,session_recall,contextual_usage]
    files = [Path(m.__file__) for m in modules]+[Path(__file__).with_name('infer_change.py'),OUT/'events.gz']
    save(OUT/'lock.json',dict(created=now(),seconds=perf_counter()-start,code=sha(Path(__file__)),seed=SEED,
         inputs={p.name:sha(p) for p in files},labels=sha(OUT/'labels.json'),n=len(labels),regimes=REGIMES,
         controls=controls,policy=POLICY,
         scope='Independent synthetic stress after observing the controlled-dose failure, before seeing these '
               'labels. 960 profiles across 7 equally represented regimes. Previously accepted history only. '
               'Stable day count 6 to 16, final interval 1,2,3,4,6 days. Sample 50 to 100 percent of '
               'view/context combinations each day. Two to four alternatives. Preference reliability 74-97%.',
         primary='Mean decision cost: wrong task 5, unnecessary question 1, right decision 0. '
                 'Transient branch vs exact same prior model with noise=0. Percentile paired bootstrap '
                 'by profile, 10000 draws. Report resolution vs abstention separately across regimes. '
                 'Not a real user frequency estimate.'))
    print(len(labels),sha(OUT/'lock.json'),(OUT/'events.gz').stat().st_size)


if __name__=='__main__':
    build()
