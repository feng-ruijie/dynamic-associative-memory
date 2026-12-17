"""Complete the old auxiliary arms in a new folder, leaving the cutoff snapshot untouched."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import json, shutil, sys

from .common import RUN, OLD, EXP, READER, read, sha, save, now, files, receipt, verify_reader

OUT=RUN/'continuation'
PREVIOUS='69aaf12f63f917e815876f72263a7bc43c47981612abb048f58cbed245c2f759'
PREFIX='f49edabf87f406a21cd11072c5d1d5340787df25e7efd60d4cb5f424d988053c'


def prepare():
    OUT.mkdir(exist_ok=True)
    assert sha(OLD/'lock.json')==PREVIOUS and sha(OLD/'raw.jsonl')==PREFIX
    for f in ('environment-0.json','setup.json','input.json','labels.json','lock.json','jobs.json','evidence.json'):
        if not (OUT/f).exists():
            shutil.copyfile(OLD/f,OUT/f)
        assert sha(OLD/f)==sha(OUT/f)
    prior=read(OLD/'pending.json')
    completed=[r['key'] for line in (OLD/'raw.jsonl').open(encoding='utf8') for r in json.loads(line)['rows']]
    wanted=[r['key'] for r in read(OUT/'jobs.json')['tasks']]
    assert len(completed)==len(set(completed))==2688
    assert set(wanted)-set(completed)==set(prior['not_returned'])
    assert len(prior['not_returned'])==1152 and prior['lock']==PREVIOUS
    receipt(OUT/'resume-check.json',dict(done=now(),frozen=PREVIOUS,completed=len(completed),
            previous_raw=PREFIX,pending=sha(OLD/'pending.json'),counts=prior['count'],code=sha(Path(__file__))))


def compare():
    from scripts.scope_study import workspace_score
    start=perf_counter()
    prepare()
    assert (OUT/'raw.jsonl').read_bytes().startswith((OLD/'raw.jsonl').read_bytes())
    rows,info=verify_reader(OUT)
    pending=set(read(OLD/'pending.json')['not_returned'])
    new={k:v for k,v in rows.items() if k in pending}
    assert len(new)==len(pending)
    env=read(OUT/'environment-2688.json')
    for k in ('dtype','model','tokenizer','config','attention','torch','transformers','weights'):
        assert info['environment'][k]==env[k]
    assert env['resumed']==2688
    # Score in the continuation folder only, using the original unmodified scoring code.
    source=workspace_score.OUT
    try:
        workspace_score.OUT=OUT
        workspace_score.run()
    finally:
        workspace_score.OUT=source
    checked=read(OLD.parent/'check/primary.json')
    current=read(OUT/'scored.json')
    assert len(current)==len(checked)==768
    for a,b in zip(checked,current,strict=True):
        assert a['id']==b['key'] and a['probe']==b['probe']
        assert all(v==b['decisions'][k]['plan'] for k,v in a['results'].items())
    extra=(OUT/'raw.jsonl').read_bytes()[len((OLD/'raw.jsonl').read_bytes()):]
    batches=[json.loads(s) for s in extra.splitlines()]
    assert {r['key'] for b in batches for r in b['rows']}==pending
    added=dict(n=len(new),input_tokens=sum(r['input_tokens'] for r in new.values()),
        output_tokens=sum(r['output_tokens'] for r in new.values()),caps=sum(r['finish']=='length' for r in new.values()),
        runtime_seconds=info['receipt']['seconds'],seconds_generating=sum(b['seconds'] for b in batches),
        api_cny=0,arms=read(OLD/'pending.json')['count'],lock=PREVIOUS,environment=env)
    receipt(OUT/'verified.json',dict(done=now(),seconds=perf_counter()-start,unchanged_primary=768,
        prefix=PREFIX,added=added,complete=info['receipt']['raw'],code=sha(Path(__file__))))
    print(added['n'],added['caps'],read(OUT/'report.json')['results']['all']['stats']['direct'])


if __name__=='__main__':
    assert __debug__
    if '--prepare' in sys.argv:
        prepare()
    else:
        compare()
