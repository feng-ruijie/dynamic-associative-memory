"""Forward-only test of previously fitted models under repeated workspace use."""
from hashlib import sha256
from random import Random
from pathlib import Path
from time import perf_counter
import gzip,json
from associative_memory import binding_confidence, episode_change, context_binding, task_resume
from associative_memory import session_recall,return_policy,contextual_usage
from .confidence import DEST
from .fit import RUN,read,sha,save,now

LONG = RUN/'stream'
LONG.mkdir(exist_ok=True)
PROFILES = 800
DAYS = 42
WARM = 12
REGIMES = ('stable','rotating','single_change','exceptions','overlap','mixed','new_context','erratic')
SEED = 73026011


def activity(seed):
    rng = Random(seed)
    kind = REGIMES[(seed-SEED)%len(REGIMES)]
    size = rng.randint(2,5)
    tasks = rng.sample(list('abcdefghijklm'),size)
    spaces = [str(i) for i in range(rng.choice((2,3,4)))]
    views = [str(i) for i in range(rng.randint(2,5))]
    positions = [(v,c) for v in views for c in spaces]
    first = rng.choice(positions)
    old = {key:rng.randrange(size) for key in positions}
    new = {k:(t+rng.randrange(1,size))%size for k,t in old.items()}
    quality = rng.uniform(.76,.99)
    switch = rng.randint(18,31)
    exceptions = set(rng.sample(range(1,DAYS+1),7))
    focus = first
    def choose(d,v,c):
        place = v,c
        if kind=='erratic' or (kind=='exceptions' and d in exceptions):
            return rng.choice(tasks)
        if kind=='overlap':
            task = ((int(v)+int(c))%size if int(v)%2 else int(v)%size)
        elif kind=='rotating':
            task = new[place] if ((d-1)//9)%2 else old[place]
        elif kind=='single_change' and d>=switch and c==first[1]:
            task = new[place]
        elif kind=='mixed':
            task = new[place] if d>=switch else old[place]
        else:
            task = old[place]
        if rng.random()>quality:
            task = (task+rng.randint(1,size-1))%size
        return tasks[task]
    def draw_context(d):
        nonlocal focus
        if kind=='new_context' and d<switch:
            return rng.choice([z for z in positions if z[0]!=first[0]])
        if rng.random()<.42:
            focus = rng.choice(positions)
        if rng.random()<.26:
            return first
        return focus
    confirmed = []
    receipt_rng = Random(seed+719451)
    for day in range(1,DAYS+1):
        v,c = draw_context(day)
        # The next user choice is sampled independently of every policy, including abstention.
        target = choose(day,v,c)
        if day>WARM:
            key = sha256(f'stream/{seed}/{day}'.encode()).hexdigest()[:20]
            observable = dict(id=key,tasks=sorted(tasks),view=v,context=c,history=confirmed[:],day=day)
            label = dict(id=key,cluster=seed,kind=kind,day=day,truth=target,
                         agreement=quality,change_day=switch)
            yield observable,label
        daily = [(v,c,target)]
        for _ in range(rng.randrange(1,5)):
            v,c = draw_context(day)
            daily.append((v,c,choose(day,v,c)))
        for v,c,t in daily:
            confirmed.append([day,t,v,c,int(receipt_rng.random()<.5)])


def build():
    begin = perf_counter()
    jobs,labels = [],[]
    for seed in range(SEED,SEED+PROFILES):
        for request,y in activity(seed):
            jobs.append(request)
            labels.append(y)
    Random(SEED+11).shuffle(jobs)
    assert all(max(e[0] for e in job['history'])<job['day'] for job in jobs)
    assert len({job['id'] for job in jobs})==PROFILES*(DAYS-WARM)
    with gzip.open(LONG/'prefixes.gz','xt',encoding='utf8',compresslevel=3) as out:
        for job in jobs:
            out.write(json.dumps(job,separators=(',',':'))+'\n')
    save(LONG/'labels.json',labels)
    assert sha(DEST/'models.json')==read(DEST/'fit.json')['models']
    save(LONG/'models.json',read(DEST/'models.json'))
    files = [Path(m.__file__) for m in (binding_confidence,episode_change,context_binding,
            task_resume,session_recall,return_policy,contextual_usage)]
    files.extend([Path(__file__).with_name('infer_stream.py'),LONG/'prefixes.gz',LONG/'models.json'])
    spec = dict(inputs={p.name:sha(p) for p in files},labels=sha(LONG/'labels.json'),
        script=sha(Path(__file__)),done=now(),seconds=perf_counter()-begin,profiles=PROFILES,
        seed=SEED,days=DAYS,warm=WARM,regimes=REGIMES,n=len(labels),
        primary='On 30 daily requests per new workspace, compare previously fitted context-only and '
                'complete experts on mean decision cost. Prediction is prior to the first visit of the day. '
                'Wrong 5 and clarification 1. Pair bootstrap by workspace seed, 10000 draws, seed 20261215. '
                'All decisions are non-executing and all outcomes are sampled independently of forecasts.',
        controls='Freeze after warm-up, retain half of confirmations, recent 7 days only, retain all, '
                 'no confirmation, ask, latest in cue, vote in cue. On the complete feedback stream alone, '
                 'apply an exploratory per-workspace confidence correction to context model with 8 prior '
                 'observations, decayed by .96 per day within score bins 0/.6/.75/.85/.95/1. '
                 'Use only previous days with confirmed choices, never learn from forecasts.',
        limits='Synthetic test. No real usage distribution or user-specific reliability claimed. Cohort '
               'deliberately spans heterogeneous routines. One correct sampled next task per day.')
    save(LONG/'lock.json',spec)
    print(len(jobs),sha(LONG/'lock.json'),(LONG/'prefixes.gz').stat().st_size)


if __name__=='__main__':
    build()
