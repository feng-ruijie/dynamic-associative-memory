"""Deterministic, outcome-independent text cache shared by semantic arms."""
from pathlib import Path
from time import perf_counter
import numpy as np
from associative_memory.v1 import evidence,request
from .common import SRC,RUN,read,save,sha,now


def inputs(cases):
    for c in cases:
        for e in c['events']:
            if e['kind'] in ('register','choice','resource','link','fact','scope'):
                yield evidence.document(e)
        for row in c['queries']:
            q=request.Request.from_input({k:v for k,v in row.items() if k!='id'})
            yield evidence.query_text(q)
            yield ' '.join(str(v) for v in (q.view,q.task,q.text) if v)


def prepare(stage):
    t=perf_counter()
    root=RUN/stage
    cases=read(root/'prefixes.json')
    all_inputs=list(inputs(cases))
    save(root/'texts.json',dict(texts=list(dict.fromkeys(all_inputs))))
    save(root/'vectors.lock.json',dict(input=sha(root/'texts.json'),code=sha(SRC/'vectors.py'),
          formatter=sha(Path(__file__)),document=sha(Path(evidence.__file__)),model='Qwen3-Embedding-0.6B',
          batch=32,window=8192,requested=len(all_inputs),unique=len(set(all_inputs)),
          source=sha(root/'prefixes.json'),done=now(),seconds=perf_counter()-t,
          notice='Exact text cache only. Every question and every historical event is retained. '
                 'No answer IDs, scores or chosen options in embedding requests.'))
    print(len(all_inputs),len(set(all_inputs)),flush=True)


def load(stage):
    root=RUN/stage
    lock=read(root/'vectors.lock.json')
    record=read(root/'vector.done.json')
    assert record['lock']==sha(root/'vectors.lock.json') and record['output']==sha(root/'vectors.npz')
    assert lock['input']==sha(root/'texts.json') and lock['source']==sha(root/'prefixes.json')
    assert lock['document']==sha(Path(evidence.__file__))
    text=read(root/'texts.json')['texts']
    with np.load(root/'vectors.npz') as data:
        x=data['x']
        assert len(x)==len(text)==record['n'] and np.allclose(np.linalg.norm(x,axis=1),1.,atol=1e-5)
        assert int(data['n'].sum())==record['input_tokens']
    table=dict(zip(text,x,strict=True))
    return evidence.Dense(lambda ss:[table[s] for s in ss],name=lock['model'])
