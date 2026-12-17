"""Forecast on numeric candidate histories only. Save compact score receipts, no task IDs."""
from datetime import datetime
from pathlib import Path
from time import perf_counter
import json,sys,hashlib
import numpy as np
if __package__:
    from associative_memory import return_policy as rp
else:
    import return_policy as rp


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def run(root,part):
    t = perf_counter()
    spec = root/(part+'.lock.json')
    lock = read(spec)
    assert not list(root.glob('*.labels.json')) and not list(root.glob('*.jsonl'))
    assert all(sha(root/k)==v for k,v in lock['files'].items())
    config = read(root/'return-context.json')
    with np.load(root/(part+'-base.npz')) as data:
        base = data['x']
        sizes = data['sizes'].astype(int)
    records = {}
    for regime in ['unaware']+lock['conditions']:
        tic = perf_counter()
        outfile = root/(part+'-'+regime+'.out.npz')
        done = root/(part+'-'+regime+'.done.json')
        if done.exists():
            assert sha(outfile)==read(done)['output'] and sha(spec)==read(done)['lock']
            records[regime]=read(done)
            continue
        if regime=='unaware':
            model = config['full']
            x = base
        else:
            with np.load(root/(part+'-'+regime+'.npz')) as clock:
                x = np.column_stack([base,clock['x']])
            model = config['response']
        raw = rp.raw_predictions(x,sizes,model['pack'])
        mass,known = rp.masses(raw,sizes,model['settings'])
        top,peak = rp.choose(mass,sizes)
        with outfile.open('xb') as f:
            np.savez_compressed(f,mass=mass.astype('<f4'),known=known.astype('<f4'),top=top.astype('i1'))
        rec = dict(output=sha(outfile),lock=sha(spec),seconds=perf_counter()-tic,n=len(top))
        with done.open('x') as f:
            json.dump(rec,f)
        records[regime] = rec
        print(regime,rec['n'],round(rec['seconds'],3),flush=True)
    with (root/(part+'.complete.json')).open('x') as f:
        json.dump(dict(records=records,done=datetime.now().astimezone().isoformat(),
                seconds=perf_counter()-t,python=sys.version,numpy=np.__version__,cpu=True,
                input_tokens=0,output_tokens=0,api_cny=0),f)


if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]),sys.argv[2])
