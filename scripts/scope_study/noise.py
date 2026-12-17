"""Hidden adoptions with unreliable first observations. Independent user streams."""
from pathlib import Path
from time import perf_counter
from random import Random
import json,gzip
from .io import RUN,read,sha,save,now,key
from associative_memory import conditional_usage,transition_filter

OUT=RUN/'noise'
N=3000
SEED=3481907
DAYS=12


def build():
    started=perf_counter()
    OUT.mkdir(exist_ok=True)
    labels=[]
    # Policies receive only the prefix and explicit feedback after each forecast.
    with gzip.open(OUT/'streams.gz','xt',encoding='utf8',compresslevel=4) as out:
        for seed in range(SEED,SEED+N):
            rng=Random(seed)
            tasks=rng.sample(list('abcdefghijk'),rng.randint(2,5))
            old,new=tasks[:2]
            q=rng.uniform(.64,.98)
            duration=rng.randint(2,18)
            first=rng.randint(8,22)
            observed=rng.choice([.5,.8,1.])
            def choice(t):
                return t if rng.random()<q else rng.choice([x for x in tasks if x!=t])
            prior=[[i,choice(old)] for i in range(1,first) if rng.random()<.8]
            visits=[d for d in range(first,first+duration) if rng.random()<.87]
            rate=rng.choice([.2,.5,.8])
            adopted=rng.random()<rate
            later=rng.random()<.25
            pivot=rng.randint(4,10)
            given=[]
            actual=[]
            for day in range(1,DAYS+1):
                state=adopted^(later and day>=pivot)
                answer=choice(new if state else old)
                actual.append(answer)
                given.append(answer if rng.random()<observed else None)
            tag=key('noisy',seed)
            obs=dict(id=tag,tasks=sorted(tasks),prior=prior,first=first,duration=duration,
                     visits=visits,temporary=new,confirmed=given)
            out.write(json.dumps(obs,separators=(',',':'))+'\n')
            labels.append(dict(id=tag,cluster=seed,actual=actual,quality=q,adopted=adopted,
                               pivot=pivot,changed_again=later,observed=observed,probability=rate))
    save(OUT/'labels.json',labels)
    files=[Path(conditional_usage.__file__),Path(transition_filter.__file__),
           Path(__file__).with_name('noise_run.py'),OUT/'streams.gz']
    save(OUT/'lock.json',dict(done=now(),seconds=perf_counter()-started,n=N,days=DAYS,seed=SEED,
         files={p.name:sha(p) for p in files},labels=sha(OUT/'labels.json'),code=sha(Path(__file__)),
         params=dict(adopt=.5,drift=.02,reliability=[.60,.75,.90,.98]),wrong_cost=5.,ask_cost=1.,
         design='New streams. A temporary preference is supplied as a typed interval. '
            'Probability of following the latent choice 0.64-0.98 including the first decision. '
            'Observed fraction 50%,80%,100%. Adoption prior .2,.5,.8 sampled in equal proportions. '
            'A second reversal occurs with probability .25. No guarantee of a voluntary choice after expiry. '
            'The observations array is consumed one step at a time strictly after scoring. '
            'Unobserved outcomes and latent parameters withheld. No use of predictions as facts.',
         primary='Paired per-decision costs of confirm-first vs all and vs post-trial counts; '
            'also report uncertainty filter vs confirm-first. 10000 bootstrap draws over complete users, '
            'seed 20261215. No tuning or exclusion based on correctness. Simulation only.'))
    print(sha(OUT/'lock.json'))


if __name__=='__main__':
    build()
