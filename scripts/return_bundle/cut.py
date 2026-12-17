"""Fault injection into observed three-hop links. No further 4B calls."""
from collections import Counter
from pathlib import Path
from time import perf_counter
from associative_memory import memory_path as mp
import numpy as np
from .fit import RUN,save,read,now,receipt,sha

OUT = RUN/'controls-path'
OUT.mkdir(exist_ok=True)


def main():
    t = perf_counter()
    source = RUN/'path'
    setup = read(source/'setup.json')
    assert sha(Path(mp.__file__))==setup['engine']
    assert all(sha(source/k)==v for k,v in setup['hashes'].items())
    inputs,labels,baseline = [read(source/file) for file in ('input.json','labels.json','forecasts.json')]
    output = []
    total = {}
    times = []
    for item,label,forecast in zip(inputs,labels,baseline,strict=True):
        assert item['key']==label['key']==forecast['key']
        events = [mp.Use(**r) for r in item['history']]
        pool = item['inputs']['pool']
        picked = label['ids']
        tests = {'original':events,
                 'without_middle_stage':[e for e in events if e.destination not in pool['source']],
                 'missing_correct_bridge':[e for e in events if not (e.source==picked['script'] and
                                                                  e.destination==picked['source'])],
                 'missing_correct_final':[e for e in events if not (e.source==picked['source'] and
                                                                 e.destination==picked['settings'])]}
        row = dict(key=item['key'],trials={})
        for key,sequence in tests.items():
            start = perf_counter()
            path = mp.retrieve(item['start'],pool,sequence,before=item['cutoff'])
            if key=='original':
                times.append((perf_counter()-start)*1000)
                assert list(path.items)==forecast['results']['adaptive']['path']['items']
            if key=='without_middle_stage':
                assert not path.items and path.missing=='source'
            correct = path.items==tuple(picked[k] for k in pool)
            assert key=='original' or not correct
            row['trials'][key] = dict(items=list(path.items),confidence_product=path.weight,miss=path.missing,
                hit=correct,commit=path.accepted(.55),support=[len(v) for v in path.support])
            counts = total.setdefault(key,Counter())
            counts['n']+=1
            counts['found']+=int(bool(path.items))
            counts['right']+=int(correct)
            counts['accepted']+=int(path.accepted(.55))
            counts['wrong_accepted']+=int(path.accepted(.55) and not correct)
        output.append(row)
    save(OUT/'events.json',output)
    dest = OUT/'summary.json'
    latency = read(dest)['ms_p50_p95'] if dest.exists() else np.percentile(times,[50,95]).tolist()
    receipt(dest,dict(done=now(),seconds=perf_counter()-t,script=sha(Path(__file__)),
        source=sha(source/'setup.json'),output=sha(OUT/'events.json'),threshold=.55,counts=total,ms_p50_p95=latency,
        note='Adversarial missing-edge sensitivity only. Truth defines what to remove, never a model input. '
             'When a true edge is removed the exact path is impossible by construction. '
             'Scores are products of estimated transition supports, not calibrated user probabilities. '
             'No claims of additional independent validation.',api_cny=0,input_tokens=0,output_tokens=0))
    print(total,latency)


if __name__=='__main__':
    main()
