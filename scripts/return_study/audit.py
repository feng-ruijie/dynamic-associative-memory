"""Recompute predictions locally and verify remote results without touching labels."""
from pathlib import Path
from time import perf_counter
import hashlib
import numpy as np
from associative_memory import adaptive_session, adaptive, return_policy as rp
from .paths import BASE, RUN, read, now, save, sha, receipt
from .predict import inputs, forecasts

LOCK = 'abc6170722cc7fd88f20105a11994031d2c5548b97c88dd5fa62e1af9432e806'


def validate(check=False):
    lock = read(RUN/'context.lock.json')
    assert sha(RUN/'context.lock.json')==LOCK
    extras = {p.name:p for p in (Path(__file__).with_name('predict.py'), Path(rp.__file__),
                                Path(adaptive.__file__),adaptive_session.CONFIG,adaptive_session.POLICY)}
    for k,v in lock['files'].items():
        assert sha(extras.get(k,RUN/k))==v,k
    packs = {k:read(RUN/(k+'.trees.json')) for k in lock['settings']}
    previous = adaptive_session.AdaptiveSessionRouter()
    for part in lock['splits']:
        path = RUN/(part+'.audit.json')
        if not path.exists():
            t = perf_counter()
            x,sizes,alt = inputs(RUN,part,lock)
            data,methods = forecasts(x,sizes,alt,lock,packs,(previous.forests,previous.policy))
            if part.startswith('old_'):
                archive = 'reserve' if part=='old_reserve' else 'regression'
                old = np.load(BASE/(archive+'.npy'),allow_pickle=False)
                names = read(BASE/(archive+'.receipt.json'))['methods']
                for k in ('adaptive','dynamic','frequency','text','latest'):
                    assert np.array_equal(data['choices'][:,methods.index(k)],old[:,names.index(k)]),k
            save(path,dict(done=now(),seconds=perf_counter()-t,lock=LOCK,methods=methods,script=sha(Path(__file__)),
                n=len(sizes),hashes={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in data.items()}))
        local = read(path)
        assert local['script']==sha(Path(__file__)) and local['lock']==LOCK
        print('local',part,round(local['seconds'],2),flush=True)
        if check:
            remote = read(RUN/(part+'.done.json'))
            archive = RUN/(part+'.forecast.npz')
            assert remote['output']==sha(archive)
            assert all(local[k]==remote[k] for k in ('n','methods','hashes','lock'))
            with np.load(archive) as z:
                assert all(hashlib.sha256(z[k].tobytes()).hexdigest()==h for k,h in local['hashes'].items())
            print('remote',part,round(remote['seconds'],2),flush=True)


if __name__ == '__main__':
    import sys
    assert __debug__
    validate('--compare' in sys.argv)
