"""Replay historical acknowledgements, independently checking the base roster."""
from itertools import groupby
from pathlib import Path
import sys,json
from time import perf_counter
import numpy as np
from associative_memory import return_receipts as rr
from .paths import RUN, read, save, sha, DAY, now
from .prepare import path_for


def build(split):
    begin = perf_counter()
    labels = read(RUN/(split+'.labels.json'))
    rng = np.random.default_rng(210161)
    ends = RUN/(split+'.receipts.jsonl')
    assert sha(ends)==read(RUN/'receipts.json')['groups'][split]['sha256']
    matrices, rewired = [], []
    with path_for(split).open(encoding='utf8') as inp, ends.open() as tape:
        for line, times in zip(inp,tape,strict=True):
            block = json.loads(line)
            h = sorted(zip(block['history'],json.loads(times),strict=True),key=lambda row:row[0][0])
            history = []
            for tick, source in groupby(h,key=lambda z:z[0][0]):
                batch = list(source)
                active = [t for t in history[-128:] if tick-t.start <= 30*DAY]
                tasks = list(dict.fromkeys(e.task for e in reversed(active)))[:10]
                valid = set(tasks)
                active = [e for e in active if e.task in valid]
                if len(tasks)>1:
                    for (_,off,target,channel,_),end in batch:
                        if split.startswith('old_') and not (off and target in valid):
                            continue
                        r = labels[len(matrices)]
                        assert (r['choices'],r['tick'],r['channel'],r['answer']) == (
                            len(tasks), tick, channel, tasks.index(target) if target in valid else -1)
                        x = rr.describe(active,tasks,tick,channel)
                        matrices.append(x)
                        if split in ('validation','test'):
                            swapped = rr.describe(active,tasks,tick,channel,permutation=rng.permutation(len(active)))
                            assert np.array_equal(swapped[:,:len(rr.STATUS)],x[:,:len(rr.STATUS)])
                            rewired.append(swapped[:,len(rr.STATUS):])
                for (_,_,task,channel,_),end in batch:
                    history.append(rr.Activity(tick,task,channel,end))
    assert len(matrices)==len(labels)
    payload = dict(x=np.concatenate(matrices))
    if rewired:
        payload['shuffled'] = np.concatenate(rewired)
    out = RUN/(split+'.time.npz')
    with out.open('xb') as dst:
        np.savez_compressed(dst,**payload)
    save(RUN/(split+'.time.json'),dict(rows=len(matrices),shape=payload['x'].shape,x=sha(out),inputs=sha(ends),
        engine=sha(Path(rr.__file__)),builder=sha(Path(__file__)),done=now(),seconds=perf_counter()-begin))
    print(split, len(matrices), out.stat().st_size, perf_counter()-begin, flush=True)


if __name__=='__main__':
    assert __debug__
    for part in sys.argv[1:]:
        build(part)
