"""Evaluate unconditional and change-aware heuristics without labels."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json,sys,gzip
from pathlib import Path
from time import perf_counter

if __package__:
    from associative_memory import episode_change as ec
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from change import episode_change as ec


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def forecast(example, options):
    history = [dict(time=day*86400000+i,id='r'+str(i),task=t,view=v,context=c)
               for i,(day,t,v,c) in enumerate(example['history'])]
    v,c = example['view'],example['context']
    candidates = example['tasks']
    def apply(**kw):
        return ec.infer(candidates,history,v,c,**{**options,**kw})
    current = apply()
    baseline = apply(noise=0.)
    static = apply(noise=0.,drift=0.)
    matches = [r['task'] for r in history if r['view']==v and r['context']==c]
    common = Counter(matches).most_common()
    majority = common[0][0] if common and (len(common)==1 or common[0][1]>common[1][1]) else None
    return dict(id=example['id'],predictions=dict(before=baseline.task,transient=current.task,
             fixed=static.task,count=majority,last=matches[-1] if matches else None,ask=None),
             posterior=current.masses,regimes=current.regimes,prior_regimes=baseline.regimes)


def run(root):
    start = perf_counter()
    assert not (root/'labels.json').exists()
    lock = json.loads((root/'lock.json').read_bytes())
    assert all(sha(root/k)==v for k,v in lock['inputs'].items())
    target = root/'decisions.gz'
    total = 0
    with gzip.open(root/'events.gz','rt',encoding='utf8') as f,gzip.open(target,'xt',encoding='utf8') as out:
        for line in f:
            row = forecast(json.loads(line),lock['policy'])
            out.write(json.dumps(row,separators=(',',':'))+'\n')
            total+=1
            if total%1000==0:
                print(total,round(perf_counter()-start,2),flush=True)
    assert total==lock['n']
    result = dict(done=datetime.now().astimezone().isoformat(),seconds=perf_counter()-start,
             n=total,output=sha(target),lock=sha(root/'lock.json'),remote_cpu=True,python=sys.version,
             input_tokens=0,output_tokens=0,api_cny=0)
    with (root/'done.json').open('x') as f:
        json.dump(result,f)
    print(result)


if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
