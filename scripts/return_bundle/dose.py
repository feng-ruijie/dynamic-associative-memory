"""Change cue binding without changing marginal frequencies or the last three days."""
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from random import Random
import json
import numpy as np

from associative_memory import local_binding as lb
from .fit import RUN, DAY, DEPLOY, read, sha, save, now

# Every day has nine accepted visits and one visit per cue pair.
LEVELS = (0,1,2,3,4)
N = 400
SEED = 771955


def make(seed,world,level):
    rng = Random(seed)
    task = rng.sample(['a','b','c'],3)
    a,b = rng.randrange(3),rng.randrange(3)
    target = task[(a+b+world)%3]
    blocks = rng.sample(range(4),4)
    stream = []
    for block in range(5):
        rotations = rng.sample(range(3),3) if block<4 else [0,1,2]
        if block in blocks[:level]:
            rotations = [world]*3
        for step,rotation in enumerate(rotations):
            day = block*3+step
            positions = [(i,j) for i in range(3) for j in range(3)]
            rng.shuffle(positions)
            for i,j in positions:
                # The task remains in exactly its old slot. Relabel only one cue.
                stream.append(dict(time=day*DAY+len(stream),id='e'+str(len(stream)),task=task[(i+j)%3],
                                 view=str(i),context=str((j-rotation)%3)))
    return stream,(str(a),str(b)),target


def invariant(history):
    return ([e['task'] for e in history],history[-27:],
            Counter((e['view'],e['task']) for e in history),Counter((e['context'],e['task']) for e in history),
            Counter((e['view'],e['context']) for e in history))


def evaluate(history,q,y,policy,permutation):
    v,c = q
    paired = [r for r in history if r['view']==v and r['context']==c]
    counts = Counter(r['task'] for r in paired)
    assert len(paired)==15 and paired[-1]['task']!=y
    pool = ['a','b','c']
    def prediction(h,**options):
        return lb.bind(pool,h,v,c,**{**policy,**options})
    res = prediction(history)
    static = prediction(history,drift=0.)
    single = prediction(history,use_joint=False)
    random = prediction([dict(row,task=history[i]['task']) for row,i in zip(history,permutation)])
    best_two = counts.most_common(2)
    majority = best_two[0][0] if len(best_two)==1 or best_two[0][1]>best_two[1][1] else None
    policies = {'latest':paired[-1]['task'],'majority':majority,'local':res.task,
                'stable':static.task,'single':single.task,'permuted':random.task}
    return dict(support=counts[y],truth=y,last=paired[-1]['task'],masses=res.masses,
            posterior=res.masses[y],weight_joint=sum(z for k,z in res.projections.items() if k.startswith('joint')),
            change=res.change,selected=policies)


def main():
    folder = RUN/'dose'
    folder.mkdir(exist_ok=True)
    begin = perf_counter()
    policy = read(DEPLOY)
    lock = dict(seed=SEED,profiles=N,steps=list(LEVELS),policy=policy,model=sha(Path(lb.__file__)),
                code=sha(Path(__file__)),protocol='Five three-day blocks. Each day visits every cue pair once. '
                'Neutral blocks have three Latin rotations. Each converted block replaces these with three '
                'copies of the hidden preference. Last three days are identical and the final joint use is '
                'a distractor in both worlds. Task order, task count, each individual cue/task count, cue-pair '
                'count, request, and current environment are identical. At zero dose both histories are identical '
                'but the intended targets differ. Clarify is appropriate at zero dose. No threshold adjustment.')
    save(folder/'lock.json',lock)
    summary = defaultdict(list)
    with (folder/'rows.jsonl').open('x',encoding='utf8') as out:
        for seed in range(SEED,SEED+N):
            anchor = None
            base = None
            for level in LEVELS:
                worlds = []
                for world in (0,1):
                    history,q,y = make(seed,world,level)
                    if anchor is None:
                        anchor = invariant(history),q
                        base = history
                    assert anchor==(invariant(history),q)
                    if level==0:
                        assert base==history
                    permutation = Random(seed+32107).sample(range(len(history)),len(history))
                    row = evaluate(history,q,y,policy,permutation)
                    assert row['support']==5+level*2
                    worlds.append(row)
                    out.write(json.dumps(dict(seed=seed,level=level,world=world,query=q,**row),
                                         separators=(',',':'))+'\n')
                assert worlds[0]['truth']!=worlds[1]['truth']
                summary[level].append(worlds)
    stats = {}
    for level,blocks in summary.items():
        rows = [r for b in blocks for r in b]
        methods = {}
        for method in rows[0]['selected']:
            hit = lambda row: row['selected'][method]==row['truth']
            methods[method] = dict(right=sum(hit(r) for r in rows),
                asked=sum(r['selected'][method] is None for r in rows),
                both=sum(all(hit(r) for r in block) for block in blocks))
        stats[str(level)] = dict(n=len(rows),joint_support=5+2*level,methods=methods,
            posterior=float(np.mean([r['posterior'] for r in rows])),
            joint_projection=float(np.mean([r['weight_joint'] for r in rows])))
        print(level,round(stats[str(level)]['posterior'],3),methods['local'],methods['majority'],flush=True)
    save(folder/'summary.json',dict(done=now(),seconds=perf_counter()-begin,stats=stats,
                    inputs=sha(folder/'lock.json'),raw=sha(folder/'rows.jsonl'),api_cny=0,
                    llm_calls=0,input_tokens=0,output_tokens=0))


if __name__=='__main__':
    assert __debug__
    main()
