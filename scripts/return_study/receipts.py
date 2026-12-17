"""Auxiliary experiment: replay availability of earlier session completions."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import json
import pyarrow.compute as pc

from scripts.session_return import corpus as c
from .prepare import path_for
from .paths import RUN, SPLITS, save, sha, now


def main():
    start = perf_counter()
    users = set()
    parts = list(SPLITS)+['old_dev','old_hold','old_reserve']
    for split in parts:
        with path_for(split).open(encoding='utf8') as f:
            for line in f:
                row = json.loads(line)
                users.add((row.get('user',row.get('actor')),row['repo']))
    groups = defaultdict(list)
    for p in c.checked():
        for b in c.pq.ParquetFile(p).iter_batches(columns=['user.id','user.type','task.id',
            'workflow_run.repository.full_name','created_at','completed_at','session_index','event.type']):
            field = pc.struct_field
            cols = [field(b['user'],'id'),field(b['user'],'type'),field(b['task'],'id'),
                    field(field(b['workflow_run'],'repository'),'full_name'),
                    pc.cast(b['created_at'],'int64'),pc.cast(b['completed_at'],'int64'),
                    b['session_index'],field(b['event'],'type')]
            for u,kind,t,r,ts,end,i,ch in zip(*(col.to_pylist() for col in cols)):
                if kind!='user' or not u or not r or not ts or not t:
                    continue
                key = c.opaque('actor',u),c.opaque('repository',r.casefold())
                if key in users:
                    groups[key].append((ts,int(i),c.opaque('task',t),ch or 'unknown',end))
    results = {}
    for part in parts:
        dest = RUN/(part+'.receipts.jsonl')
        missing = bad = count = 0
        with path_for(part).open(encoding='utf8') as inp, dest.open('x',encoding='utf8',newline='\n') as out:
            for line in inp:
                entry = json.loads(line)
                candidates = groups[entry.get('user',entry.get('actor')),entry['repo']]
                h = entry['history']
                if part in SPLITS:
                    assert len(candidates)==len(h)
                    origin = min(e[0] for e in candidates)
                else:
                    # Old splits filtered empty text. Recover a unique origin from
                    # the first retained task and sequence, without using any end time.
                    t,i,task,ch,_ = h[0]
                    origins = {v[0]-t for v in candidates if v[1:4]==(i,task,ch)}
                    assert len(origins)==1
                    origin, = origins
                index = defaultdict(list)
                for ts,i,t,ch,end in candidates:
                    index[(ts-origin,i,t,ch)].append(end)
                times = []
                for t,i,task,ch,_ in h:
                    keys = index[t,i,task,ch]
                    assert keys
                    end = keys.pop(0)
                    count += 1
                    if end is None:
                        missing += 1
                        times.append(None)
                    elif end < origin+t:
                        bad += 1
                        times.append(None)
                    else:
                        times.append(end-origin)
                out.write(json.dumps(times,separators=(',',':'))+'\n')
        results[part] = dict(rows=count,missing=missing,before_start=bad,sha256=sha(dest))
        print(part,results[part],flush=True)
    save(RUN/'receipts.json',dict(script=sha(Path(__file__)),groups=results,done=now(),
         seconds=perf_counter()-start,policy='Only completed_at for prior sessions when strictly earlier '
         'than the request. Withhold even the existence of a later receipt. No future duration, state, '
         'result, identity or error enters the design. Missing and not-yet-received are equivalent.'))


if __name__ == '__main__':
    assert __debug__
    main()
