"""Anonymous prefix-only inference on shuffled, independent requests."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys,json,gzip
import numpy as np

if __package__:
    from associative_memory import binding_confidence as bc
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from stream import binding_confidence as bc


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def forecast(row,models,warm):
    ids = row['tasks']
    v,c = row['view'],row['context']
    assert all(x[0]<row['day'] for x in row['history'])
    stream = [dict(id='h'+str(i),time=d*86400000+i,task=t,view=a,context=b,
                   day=d,observed=observed) for i,(d,t,a,b,observed) in enumerate(row['history'])]
    answers = {}
    settings = dict(frozen=[r for r in stream if r['day']<=warm],
                    half=[r for r in stream if r['observed']],
                    week=[r for r in stream if r['day']>=row['day']-7],all=stream)
    for mode,events in settings.items():
        tasks,x,found = bc.design(ids,events,v,c)
        for name in (('count','recent','context','complete') if mode=='all' else ('context',)):
            m = models[name]
            scores = bc.classify(x,np.asarray([len(tasks)]),m)
            index = int(scores.argmax())
            supported = found and int((scores==scores[index]).sum())==1
            conf = float(bc.rp.sigmoid(m['slope']*scores[index]+m['bias']))
            task = tasks[index]
            key = name if mode=='all' else mode
            answers[key] = dict(raw=task,confidence=conf,available=supported,
                                task=task if supported and conf>.8 else None)
    matched = [r['task'] for r in stream if r['view']==v and r['context']==c]
    common = Counter(matched).most_common()
    answers['latest'] = dict(task=stream[-1]['task'])
    answers['last_pair'] = dict(task=matched[-1] if matched else None)
    answers['majority'] = dict(task=common[0][0] if common and (len(common)==1 or common[0][1]>common[1][1]) else None)
    answers['ask'] = dict(task=None)
    return dict(id=row['id'],answers=answers)


def run(root):
    t = perf_counter()
    lock = json.loads((root/'lock.json').read_bytes())
    assert not (root/'labels.json').exists()
    assert all(sha(root/k)==v for k,v in lock['inputs'].items())
    models = json.loads((root/'models.json').read_bytes())
    path = root/'forecasts.gz'
    with gzip.open(root/'prefixes.gz','rt') as inp,gzip.open(path,'xt',compresslevel=4) as out:
        n = 0
        for line in inp:
            answer = forecast(json.loads(line),models,lock['warm'])
            out.write(json.dumps(answer,separators=(',',':'))+'\n')
            n+=1
            if n%500==0:
                print(n,round(perf_counter()-t,2),flush=True)
    assert n==lock['n']
    result = dict(done=datetime.now().astimezone().isoformat(),seconds=perf_counter()-t,n=n,
                  output=sha(path),lock=sha(root/'lock.json'),api_cny=0,input_tokens=0,output_tokens=0,
                  python=sys.version,numpy=np.__version__,compute='CPU')
    with (root/'done.json').open('x') as f:
        json.dump(result,f)
    print(result)


if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
