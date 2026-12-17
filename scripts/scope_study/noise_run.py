"""Each forecast sees only the previous observed choices."""
from datetime import datetime
from time import perf_counter
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,gzip,sys

if __package__:
    from associative_memory import conditional_usage as cu,transition_filter as tf
else:
    import conditional_usage as cu,transition_filter as tf


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def forecast(row,parameters):
    models={name:cu.ConditionalUsage(name) for name in
            ('all','quarantine','confirm','ask_once','ask_quarantine','last')}
    prior=list(map(tuple,row['prior']))
    first=row['first']
    stop=first+row['duration']
    uncertainty=tf.TransitionFilter(row['tasks'],prior,row['temporary'],**parameters)
    for m in models.values():
        for d,k in prior:
            m.observe(key='p'+str(d),day=d,page='x',item=k)
        m.apply(cu.Trial('e','x',row['temporary'],first,stop))
        for day in row['visits']:
            m.observe(key='v'+str(day),page='x',item=row['temporary'],day=day)
    seen=[]
    output=[]
    for i in range(len(row['confirmed'])):
        t=stop+i
        predictions={name:m.suggest(day=t,page='x',available=row['tasks']).item for name,m in models.items()}
        counts=Counter(seen).most_common()
        predictions['post_count']=counts[0][0] if counts and (len(counts)==1 or counts[0][1]>counts[1][1]) else None
        predictions['post_first']=seen[0] if seen else None
        predictions['post_last']=seen[-1] if seen else None
        predictions['always_ask']=None
        predictions['belief']=uncertainty.pick(i+1)
        predictions['ask_all']=predictions['all'] if seen else None
        output.append(dict(choices=predictions,distribution=uncertainty.forecast(i+1),confirmed=len(seen)))
        # Never inspect this observation until the decisions have been frozen.
        observed=row['confirmed'][i]
        if observed is not None:
            seen.append(observed)
            uncertainty.confirm(i+1,observed=observed)
            for m in models.values():
                m.observe(key='r'+str(i),day=t,page='x',item=observed)
    return dict(id=row['id'],answers=output)


def run(root):
    t=perf_counter()
    lock=json.loads((root/'lock.json').read_bytes())
    assert not (root/'labels.json').exists()
    assert all(sha(root/k)==v for k,v in lock['files'].items())
    path=root/'results.gz'
    with gzip.open(root/'streams.gz','rt') as stream,gzip.open(path,'xt',compresslevel=3) as out:
        for n,line in enumerate(stream,1):
            item=forecast(json.loads(line),lock['params'])
            out.write(json.dumps(item,separators=(',',':'))+'\n')
            if n%500==0:
                print(n,round(perf_counter()-t,1),flush=True)
    assert n==lock['n']
    info=dict(done=datetime.now().astimezone().isoformat(),seconds=perf_counter()-t,n=n,output=sha(path),
         lock=sha(root/'lock.json'),python=sys.version,device='CPU',api_cny=0,input_tokens=0,output_tokens=0)
    with (root/'done.json').open('x') as f:
        json.dump(info,f)
    print(info,flush=True)


if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
