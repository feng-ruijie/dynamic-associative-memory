"""Remote execution of locked forecasts, without workspace IDs, labels or prompts."""
from pathlib import Path
from datetime import datetime
from time import perf_counter
import hashlib, json, sys
import numpy as np
if __package__:
    from associative_memory import adaptive as a, return_policy as rp
else:
    import adaptive as a, return_policy as rp


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def inputs(root, part, lock):
    with np.load(root/(part+'.npz')) as z, np.load(root/(part+'.time.npz')) as t:
        sizes = z['sizes'].astype(int)
        x = np.column_stack([z['x'],t['x']])
        if 'shuffled' in z:
            alt = x.copy()
            alt[:,lock['base_binding']] = z['shuffled']
            alt[:,lock['response_pair']] = t['shuffled'][:,11:25]
            assert np.array_equal(x[:,lock['direct']],alt[:,lock['direct']])
        else:
            alt = None
    return x, sizes, alt


def models(root):
    prior = read(root/'session-return.json')
    incumbent = read(root/'adaptive-session.json')
    freq = incumbent['frequency']
    forests = dict(frequency=(freq['columns'],freq['params']),dynamic=(35,prior['head']['params']),
                   **{'return':(35,incumbent['older'])})
    return forests,incumbent['policy']


def forecasts(x,sizes,alt,lock,packs,prior):
    cols = lock['columns']
    starts = np.cumsum(sizes)-sizes
    results = {}
    mass,w,votes = a.predict(x[:,:35],sizes,cols[:35],*prior)
    for key,idx in [('latest',0),('text',1),('frequency',2),('dynamic',3)]:
        results[key] = votes[:,idx],None
    results['adaptive'] = mass,None
    for key,field in [('last_channel','same_stream'),('last_completed','latest_ack')]:
        tally = x[:,cols.index(field)].astype(float)
        tally[starts[np.add.reduceat(tally,starts)==0]]=1.
        results[key] = rp.normalize(tally,sizes),None
    for group,model in packs.items():
        raw = rp.raw_predictions(x,sizes,model)
        for name,settings in lock['settings'][group].items():
            results[name] = rp.masses(raw,sizes,settings)
        if group=='response' and alt is not None:
            for arm,columns in [('shuffle',lock['disrupt']),('shuffle_response',lock['response_pair']),
                                ('shuffle_history',lock['base_binding'])]:
                changed = x.copy()
                changed[:,columns] = alt[:,columns]
                req = rp.raw_predictions(changed,sizes,model)
                results[arm] = rp.masses(req,sizes,lock['settings']['response']['response'])
    choices,peaks,priors,probs = [],[],[],[]
    for key,(p,known) in results.items():
        guess,peak = rp.choose(p,sizes)
        assert np.allclose(np.add.reduceat(p,starts),1.) and np.all((guess>=0)&(guess<sizes))
        choices.append(guess)
        peaks.append(peak)
        priors.append(known if known is not None else np.ones(len(sizes)))
        probs.append(p)
    data = {key:np.column_stack(rows).astype('i1' if key=='choices' else '<f4')
            for key,rows in [('choices',choices),('peaks',peaks),('known',priors),('votes',probs)]}
    return data, list(results)


def main(root):
    lock = read(root/'context.lock.json')
    assert not list(root.glob('*.labels.json')) and not list(root.glob('*.jsonl'))
    assert all(sha(root/key)==digest for key,digest in lock['files'].items())
    packs = {key:read(root/(key+'.trees.json')) for key in lock['settings']}
    prior = models(root)
    for part in lock['splits']:
        out = root/(part+'.forecast.npz')
        receipt = root/(part+'.done.json')
        if receipt.exists():
            assert sha(out)==read(receipt)['output'] and sha(root/'context.lock.json')==read(receipt)['lock']
            continue
        t = perf_counter()
        x,sizes,alt = inputs(root,part,lock)
        data,methods = forecasts(x,sizes,alt,lock,packs,prior)
        with out.open('xb') as f:
            np.savez_compressed(f,**data)
        status = dict(part=part,finished=datetime.now().astimezone().isoformat(),seconds=perf_counter()-t,
            n=len(sizes),methods=methods,output=sha(out),lock=sha(root/'context.lock.json'),
            hashes={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in data.items()},
            python=sys.version,numpy=np.__version__,device='cpu',input_tokens=0,output_tokens=0,api_cny=0)
        with receipt.open('x') as f:
            json.dump(status,f)
        print(part,len(sizes),round(status['seconds'],2),sha(out),flush=True)


if __name__=='__main__':
    assert __debug__
    main(Path(sys.argv[1]))
