"""Produce strictly prefix-only design matrices. Evaluation-only metadata stays local."""
from pathlib import Path
from time import perf_counter
from itertools import groupby
import json, sys
import numpy as np

from associative_memory import session_context as ctx, session_recall as sr
from .paths import RUN, BASE, PREVIOUS, SPLITS, now, save, read, sha, DAY


def path_for(split):
    if split in SPLITS:
        path = RUN/(split+'.jsonl')
        assert sha(path) == read(RUN/'split.json')['groups'][split]['sha256']
    else:
        assert split in ('old_dev','old_hold','old_reserve')
        src = BASE/'reserve' if split == 'old_reserve' else PREVIOUS
        name = 'dev' if split=='old_dev' else 'hold'
        path = src/(name+'.history.jsonl')
        assert sha(path) == read(src/'split.json')['groups'][name]['sha256']
    return path


def entries(split):
    with path_for(split).open(encoding='utf8') as stream:
        for line in stream:
            block = json.loads(line)
            history = sorted(block['history'],key=lambda r:r[0])
            actor = block.get('actor',block.get('user'))
            repo = block['repo']
            model = ctx.ContextRecall()
            for tick, group in groupby(history,key=lambda r:r[0]):
                batch = list(group)
                tasks, past = model.visible(tick)
                if len(tasks)>1:
                    for _,offset,task,channel,tokens in batch:
                        ans = tasks.index(task) if task in tasks else -1
                        returning = bool(offset and ans>=0)
                        if split.startswith('old_') and not returning:
                            continue
                        delta = tick-max(e.when for e in past if e.task==task) if ans>=0 else -1
                        label = dict(user=actor,repo=repo,cluster=block.get('cluster',repo),answer=ans,
                                     returning=returning,gap=delta,n_terms=len(tokens),channel=channel,
                                     tick=tick,tied=len(batch)>1,choices=len(tasks))
                        yield model,tick,channel,tuple(tokens),label
                for _,_,task,channel,tokens in batch:
                    model.observe(sr.Visit(tick,task,channel,tuple(tokens)))


def prepare(split):
    begin = perf_counter()
    path = path_for(split)
    out = RUN/(split+'.npz')
    label = RUN/(split+'.labels.json')
    meta = RUN/(split+'.meta.json')
    if meta.exists():
        m = read(meta)
        assert all(m[k]==sha(f) for k,f in [('x',out),('y',label),('source',path),
                  ('builder',Path(__file__)),('context',Path(ctx.__file__)),('base',Path(sr.__file__))])
        print(split,'verified existing',m['n'],flush=True)
        return
    rng = np.random.default_rng(210161)
    matrix,alt,rows = [],[],[]
    for model,tick,channel,tokens,row in entries(split):
        tasks,x = model.design(tick,channel,tokens)
        assert len(tasks)==row['choices']
        matrix.append(x)
        if split in ('validation','test'):
            p = rng.permutation(len(model.visible(tick)[1]))
            _,z = model.design(tick,channel,tokens,permutation=p)
            assert np.array_equal(x[:,ctx.STATIC],z[:,ctx.STATIC])
            alt.append(z[:,ctx.DYNAMIC])
        rows.append(row)
    payload = dict(x=np.concatenate(matrix),sizes=np.array([r['choices'] for r in rows],dtype='uint8'))
    if alt:
        payload['shuffled'] = np.concatenate(alt)
    if split.startswith('old_'):
        old = read(path.with_name(path.name.replace('history.jsonl','evaluation.json')))
        assert len(old)==len(rows)
        assert all(all(a[k]==b[k] for k in ('repo','user','tick','answer','choices')) for a,b in zip(rows,old))
    with out.open('xb') as target:
        np.savez_compressed(target,**payload)
    save(label,rows)
    receipt = dict(split=split,n=len(rows),shape=payload['x'].shape,x=sha(out),y=sha(label),
                   source=sha(path),builder=sha(Path(__file__)),context=sha(Path(ctx.__file__)),
                   base=sha(Path(sr.__file__)),done=now(),seconds=perf_counter()-begin)
    save(meta,receipt)
    print(split,len(rows),payload['x'].shape,out.stat().st_size,round(receipt['seconds'],2),flush=True)


if __name__ == '__main__':
    assert __debug__
    for part in sys.argv[1:]:
        prepare(part)
