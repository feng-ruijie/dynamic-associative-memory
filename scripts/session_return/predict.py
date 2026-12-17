"""Predict from anonymous numeric features only. No texts, identities or target labels."""
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys,json
import numpy as np
if __package__:
    from .nonlinear import predict
else:
    from nonlinear import predict


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def inference(root,plan,train=False):
    part='dev' if train else 'hold'
    data=np.load(root/(part+'.design.npz'),allow_pickle=False)
    fit=json.loads((root/'heads.json').read_bytes())
    sizes=data['sizes'].astype(int)
    base=data['X']
    assert np.isfinite(base).all() and len(base)==sum(sizes)
    slots=np.cumsum(sizes)-sizes
    assert min(sizes)>=2
    agents={}
    for name,model in fit.items():
        y,p=predict(base,sizes,model)
        agents[name]=y
        assert np.allclose(np.add.reduceat(p,slots),1.)
    agents['latest']=np.zeros(len(sizes),dtype=int)
    for k in ('count','best','cue_mass'):
        col=base[:,plan['features'].index(k)]
        largest=np.repeat(np.maximum.reduceat(col,slots),sizes)
        top=np.flatnonzero(col==largest)
        agents['raw_'+k]=top[np.searchsorted(top,slots)]-slots
    if not train:
        rewired=base.copy()
        rewired[:,plan['boundary']:]=data['permuted']
        agents['shuffled']=predict(rewired,sizes,fit['dynamic'])[0]
        for name in ('content','frequency'):
            assert np.array_equal(agents[name],predict(rewired,sizes,fit[name])[0])
    assert all(np.all((v>=0)&(v<sizes)) for v in agents.values())
    return np.column_stack(list(agents.values())).astype('int8'),list(agents)


def run(root):
    start=perf_counter()
    plan=json.loads((root/'locked.json').read_bytes())
    assert not list(root.glob('*.evaluation.json')) and not list(root.glob('*.history.jsonl'))
    assert all(sha(root/f)==h for f,h in plan['hashes'].items())
    predictions,agents=inference(root,plan)
    output=root/'predictions.npy'
    assert not output.exists()
    np.save(output,predictions,allow_pickle=False)
    receipt=dict(time=datetime.now().astimezone().isoformat(),seconds=perf_counter()-start,
         rows=len(predictions),agents=agents,lock=sha(root/'locked.json'),predictions=sha(output),
         cpu_only=True,numpy=np.__version__,python=sys.version,model_calls=0,api_cny=0,input_tokens=0,output_tokens=0)
    with (root/'done.json').open('x',encoding='utf8') as f:
        json.dump(receipt,f)
    print(receipt)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
