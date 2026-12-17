"""Run-local immutable receipts. Keep answer keys off the remote machine."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'scripts/v1_study'
CORE = ROOT / 'associative_memory/v1'
EXP = ROOT / 'benchmarks/reproduction/experiments'
RUN = ROOT / 'runs/agent-memory-v1-20261215'
RUN.mkdir(parents=True, exist_ok=True)
OLD = ROOT / 'runs/association-scope-20261215/workspace'
READER = ROOT / 'scripts/return_study/reader.py'
DAY = 86_400_000


def now():
    return datetime.now().astimezone().isoformat()


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def encode(data):
    return json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def key(*items):
    return hashlib.sha256(encode(items).encode()).hexdigest()[:24]


def save(path, obj):
    data=(encode(obj)+'\n').encode()
    if path.exists():
        if json.loads(data)!=read(path):
            raise FileExistsError(path)
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('xb') as out:
        out.write(data)


def receipt(path, obj):
    if path.exists():
        snapshot=read(path)
        for field in ('done','seconds','elapsed','timing'):
            if field in obj:
                obj[field]=snapshot[field]
    save(path,obj)


def files(paths):
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(paths))}


def prepare_jobs(path,system,jobs,links,seed,protocol,*,sources=(),batch=12,limit=2048):
    assert len(jobs)==len(links)==len({j['key'] for j in jobs})
    assert {j['key'] for j in jobs}=={r['job'] for r in links}
    assert all(set(job)=={'key','user'} for job in jobs)
    ordered=jobs.copy()
    Random(seed).shuffle(ordered)
    save(path/'jobs.json',dict(system=system,tasks=ordered))
    save(path/'evidence.json',links)
    save(path/'setup.json',dict(seed=seed,protocol=protocol,links=sha(path/'evidence.json'),
         code=files([Path(__file__),*sources]),calls=len(jobs),input=sha(path/'jobs.json')))
    save(path/'lock.json',dict(registered=now(),jobs=sha(path/'jobs.json'),reader=sha(READER),
        setup=sha(path/'setup.json'),model='Qwen3.5-4B',dtype='bf16',do_sample=False,
        enable_thinking=False,max_new_tokens=limit,context=16384,truncation=False,batch=batch,
        n=len(jobs),retries='No retries for returned answers. Split only on pre-response out-of-memory.'))
    print(path.name,len(jobs),sha(path/'lock.json'),flush=True)


def verify_reader(folder):
    spec=read(folder/'lock.json')
    lock=sha(folder/'lock.json')
    assert sha(folder/'jobs.json')==spec['jobs'] and sha(READER)==spec['reader']
    assert sha(folder/'setup.json')==spec['setup']
    if 'links' in read(folder/'setup.json'):
        assert read(folder/'setup.json')['links']==sha(folder/'evidence.json')
    assert (folder/'read.exit').read_text().strip()=='0'
    receipt=read(folder/'finished.json')
    assert lock==receipt['lock'] and sha(folder/'raw.jsonl')==receipt['raw']
    rows={}
    batches=[]
    with (folder/'raw.jsonl').open(encoding='utf8') as f:
        for line in f:
            block=json.loads(line)
            assert block['lock']==lock
            batches.append(block['seconds'])
            for row in block['rows']:
                assert row['key'] not in rows and row['input_tokens']<=block['width']
                assert row['output_tokens']==len(row['raw_ids'])<=spec['max_new_tokens']
                assert block['width']+spec['max_new_tokens']<=spec['context']
                rows[row['key']]=row
    assert set(rows)=={v['key'] for v in read(folder/'jobs.json')['tasks']}
    assert len(rows)==spec['n']==receipt['n']
    assert sum(r['finish']=='length' for r in rows.values())==receipt['caps']
    for metric in ('input_tokens','output_tokens'):
        assert sum(r[metric] for r in rows.values())==receipt[metric]
    return rows,dict(receipt=receipt,lock=spec,batches=len(batches),generate_seconds=sum(batches),
        max_input=max(r['input_tokens'] for r in rows.values()),max_output=max(r['output_tokens'] for r in rows.values()),
        environment=read(folder/'environment-0.json'))
