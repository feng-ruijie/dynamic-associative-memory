"""Three-hop co-use experiment. Artifacts are never seen together in one event."""
from collections import Counter
from dataclasses import asdict,replace
from hashlib import sha256
from random import Random
from time import perf_counter
from pathlib import Path

from associative_memory import memory_path as mp
from .fit import RUN,DAY,sha,read,save,now
from .build import codes, values, message, SYS, ROLES
from scripts.return_study.seal import seal

OUT = RUN/'path'
SEED = 1174003
N = 32
KINDS = ('short','steady','switch','lapse','retry','two_shifts')
ARMS = ('binary','last','count','decay','adaptive','shuffled')


def make(seed,mode,world):
    rng = Random(seed)
    pool = {k:[k+'/'+z for z in codes(rng)] for k in ROLES}
    catalog,temporary = {},{}
    for role,ids in pool.items():
        for key,value in zip(ids,codes(rng),strict=True):
            if role=='settings':
                catalog[key]=dict(profile=value,workers=rng.choice((1,2,3,5,7)))
                temporary[key]=codes(rng)[0]
            else:
                catalog[key]={role:value}
    override = rng.choice([None,None,4,6])
    text = f'再测一轮，这次并发取 {override}。' if override else '隔了一周，再帮我跑一次。'
    info = dict(project='联调项目',text=text,pool=pool,catalog=catalog,temporary=temporary)
    nodes = [['desk/A','desk/B','desk/C'],*pool.values()]
    focus = rng.randrange(3)
    start = nodes[0][focus]
    days = 3 if mode=='short' else rng.randint(9,14)
    offsets = [rng.randrange(3) for _ in ROLES]
    breaks = [days-4,days-3,days-5]

    def true_shift(i,d):
        shift = offsets[i] + (world if i==1 else 0)
        if d>breaks[i] and ((mode=='switch' and i==1) or (mode=='two_shifts' and i in (1,2))):
            shift += 1
        return shift%3

    h = []
    altered = []
    for d in range(1,days+1):
        for stage in range(3):
            # History comprises three separate interactions per stage and day.
            # Within a batch the node counts and timestamps match in both worlds.
            occasional = rng.random()<.09
            if mode in ('lapse','retry') and d==days and stage==1:
                occasional = True
            offset = (true_shift(stage,d)+(rng.choice((1,2)) if occasional else 0))%3
            reps = 10 if mode=='retry' and d==days and stage==1 else 1
            for rep in range(reps):
                order = rng.sample(range(3),3)
                perturb = Random(seed*1297+d*109+stage*11+rep).sample(order,3)
                for j,wrong in zip(order,perturb,strict=True):
                    node = nodes[stage][(j-offset)%3]
                    item = mp.Use('r'+str(len(h)),d*DAY+stage*3600000+rep*60000,node,nodes[stage+1][j])
                    h.append(item)
                    altered.append(replace(item,source=nodes[stage][(wrong-offset)%3]))
    current = focus
    target = {}
    for i,role in enumerate(ROLES):
        current = (current+true_shift(i,days+1))%3
        target[role] = nodes[i+1][current]
    before = (days+7)*DAY+7500000
    return start,h,altered,before,info,target,override


def main():
    begin = perf_counter()
    OUT.mkdir(exist_ok=True)
    inputs,labels,forecasts,links,jobs = [],[],[],[],[]
    for profile in range(N):
        for k,kind in enumerate(KINDS):
            seed = SEED+profile*131+k*17
            fixed,other = None,None
            for world in (0,1):
                start,events,swapped,cutoff,info,truth,override = make(seed,kind,world)
                checkpoint = (start,info,Counter((e.tick,e.destination) for e in events),
                              Counter((e.tick,e.source) for e in events))
                if fixed is not None:
                    assert fixed==checkpoint and other['script']==truth['script']
                    assert other['source']!=truth['source'] and other['settings']!=truth['settings']
                fixed,other = checkpoint,truth
                assert not any(e.source==start and e.destination in
                               info['pool']['source']+info['pool']['settings'] for e in events)
                key = sha256(f'links/{seed}/{world}'.encode()).hexdigest()[:18]
                inputs.append(dict(key=key,inputs=info,start=start,cutoff=cutoff,history=[asdict(e) for e in events],
                                   rewired=[e.source for e in swapped]))
                labels.append(dict(key=key,pair=seed,domain=profile,world=world,scenario=kind,
                    ids=truth,truth=values(info,truth,override),override=override))
                choices = {}
                for arm in ARMS:
                    history = swapped if arm=='shuffled' else events
                    rule = 'adaptive' if arm=='shuffled' else arm
                    answer = mp.retrieve(start,info['pool'],history,before=cutoff,rule=rule)
                    assert not answer.missing and len(answer.items)==3 and all(answer.support)
                    ids = dict(zip(ROLES,answer.items,strict=True))
                    choices[arm]=dict(selected=ids,path=asdict(answer))
                    handle = sha256((key+arm).encode()).hexdigest()[:20]
                    jobs.append(dict(key=handle,user=message(info,ids)))
                    links.append(dict(key=key,method=arm,job=handle))
                forecasts.append(dict(key=key,results=choices))
    Random(SEED+11).shuffle(jobs)
    files = {'input.json':inputs,'labels.json':labels,'forecasts.json':forecasts,
             'evidence.json':links,'jobs.json':dict(system=SYS,tasks=jobs)}
    for name,obj in files.items():
        save(OUT/name,obj)
    lock = dict(done=now(),seconds=perf_counter()-begin,arms=ARMS,scenarios=KINDS,profiles=N,
         questions=len(labels),calls=len(jobs),seed=SEED,script=sha(Path(__file__)),
         engine=sha(Path(mp.__file__)),posterior=sha(Path(mp.episode_change.__file__)),
         hashes={f:sha(OUT/f) for f in files},
         primary='Recover all three references at fixed three-record budget. Adaptive path decoding vs '
                 'pair counts, fixed .80 decay and static binary co-use. Secondary exact downstream BF16 '
                 'arguments. Paired world success requires both assignments correct. Bootstrap whole '
                 'profiles 10000 times. Synthetic diagnostic, latent task preference independent of policy. '
                 'The cue is directly adjacent to scripts only. Intermediate links change, while the full '
                 'catalog, request, per-node use times and marginal frequencies are unchanged in each pair. '
                 'All roles forced to choose. This does not imply an action is authorized.')
    save(OUT/'setup.json',lock)
    print(len(labels),len(jobs),round(lock['seconds'],2))
    seal(OUT)


if __name__=='__main__':
    assert __debug__
    main()
