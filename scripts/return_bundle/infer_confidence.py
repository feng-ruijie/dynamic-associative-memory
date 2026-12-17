"""Apply calibrated policies to independent query prefixes, without future tasks."""
from collections import Counter
from datetime import datetime
from pathlib import Path
from random import Random
from time import perf_counter
import json,sys,gzip
import numpy as np
if __package__:
    from associative_memory import binding_confidence as bc
    from .infer_change import sha
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from confidence import binding_confidence as bc
    from hashlib import sha256
    def sha(p):
        return sha256(p.read_bytes()).hexdigest()


def calculate(row,models,price):
    h = [dict(time=d*86400000+i,id='n'+str(i),task=t,view=v,context=c)
         for i,(d,t,v,c) in enumerate(row['history'])]
    tasks,v,c = row['tasks'],row['view'],row['context']
    pair = [e['task'] for e in h if e['view']==v and e['context']==c]
    cnt = Counter(pair).most_common()
    majority = cnt[0][0] if cnt and (len(cnt)==1 or cnt[0][1]>cnt[1][1]) else None
    choices = dict(always_ask=None,latest=pair[-1] if pair else None,majority=majority,
        original=bc.ec.infer(tasks,h,v,c,noise=0.).task,
        transient=bc.ec.infer(tasks,h,v,c).task,fixed=bc.ec.infer(tasks,h,v,c,noise=0.,drift=0.).task)
    probs,forced = {},{}
    rng = Random(int(row['id'],16)+345)
    offsets = rng.sample(range(len(h)),len(h))
    perm = [dict(e,view=h[j]['view'],context=h[j]['context']) for e,j in zip(h,offsets)]
    for data,selected in [(h,models),(perm,{'permuted':models['complete']})]:
        order,x,found = bc.design(tasks,data,v,c)
        for name,model in selected.items():
            raw = bc.classify(x,np.array([len(tasks)]),model)
            k = int(raw.argmax())
            confident = float(bc.rp.sigmoid(model['slope']*raw[k]+model['bias']))
            probs[name] = confident
            forced[name] = order[k]
            choices[name] = (order[k] if found and (1.-confident)*price<1. and
                             int((raw==raw[k]).sum())==1 else None)
    return dict(id=row['id'],policies=choices,forced=forced,confidence=probs)


def run(root):
    start = perf_counter()
    lock = json.loads((root/'lock.json').read_bytes())
    assert all(sha(root/k)==v for k,v in lock['inputs'].items())
    assert not (root/'labels.json').exists()
    models = json.loads((root/'models.json').read_bytes())
    path = root/'forecasts.gz'
    with gzip.open(root/'requests.gz','rt') as f,gzip.open(path,'xt') as out:
        n = 0
        for line in f:
            row = calculate(json.loads(line),models,lock['wrong_cost'])
            out.write(json.dumps(row,separators=(',',':'))+'\n')
            n+=1
            if n%500==0:
                print(n,round(perf_counter()-start,2),flush=True)
    assert n==lock['n']
    result = dict(done=datetime.now().astimezone().isoformat(),seconds=perf_counter()-start,n=n,
                  output=sha(path),lock=sha(root/'lock.json'),api_cny=0,input_tokens=0,output_tokens=0,
                  python=sys.version,numpy=np.__version__,compute='CPU')
    with (root/'done.json').open('x') as f:
        json.dump(result,f)
    print(result)


if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
