"""Acquire only git trees & history of public projects. Never check out or execute source."""
from concurrent.futures import ThreadPoolExecutor
import json,os,subprocess,sys,re
from time import perf_counter
from pathlib import Path
from scripts.return_study.paths import ROOT,now,save,read,sha,receipt,EXP

RUN = ROOT/'runs/companion-history-20261215'
CACHE = ROOT/'.local/datasets/change-prefixes-20261215'
SOURCE = RUN/'source'
SOURCE.mkdir(exist_ok=True,parents=True)
GROUPS = {
    'train': ['pallets/flask','pallets/click','psf/requests','encode/httpx','python-pillow/Pillow',
              'astral-sh/ruff','vitejs/vite','gin-gonic/gin','prettier/prettier','tiangolo/typer'],
    'validate': ['pallets/jinja','python/mypy','pydantic/pydantic','fastify/fastify','BurntSushi/ripgrep','go-chi/chi'],
    'test': ['pytest-dev/pytest','django/django','numpy/numpy','matplotlib/matplotlib','scikit-learn/scikit-learn',
             'sphinx-doc/sphinx','python-poetry/poetry','encode/starlette','Textualize/rich','fastapi/fastapi',
             'tokio-rs/tokio','serde-rs/serde','sharkdp/bat','cli/cli','spf13/cobra','gohugoio/hugo',
             'eslint/eslint','vuejs/core','expressjs/express','rollup/rollup','axios/axios','vitest-dev/vitest',
             'golang/tools','babel/babel']}
DEPTH = 1600
LIMIT = 1400
SETTINGS = dict(groups=GROUPS,depth=DEPTH,commit_limit=LIMIT,chronology='First parent of default branch, '
        'reverse to chronological ancestry. Merge changes vs first parent. Use the oldest retained row as '
        'boundary only. No messages, authors, patch data, branch names or network data enter prediction.',
        access='Public GitHub repositories, partial bare clone with blob:none. File names and change status '
        'only in exported rows. No workspace source uploaded. Never execute repository code.',
        missing='Log retrieval failures. Retry the same project only; no score-based substitution.')


def slug(repo):
    return repo.replace('/','--')


def execute(args,cwd,timeout=180):
    env = dict(os.environ,GIT_TERMINAL_PROMPT='0',GIT_NO_LAZY_FETCH='1',GIT_OPTIONAL_LOCKS='0')
    return subprocess.run(['git','-c','credential.helper=','-c','core.askpass=','-c','protocol.version=2',
        '-c','http.lowSpeedLimit=1024','-c','http.lowSpeedTime=30',*args],cwd=cwd,
        env=env,capture_output=True,timeout=timeout,check=True)


def decode(raw):
    records = []
    for entry in raw.split(b'\x1e')[1:]:
        rev,seconds,*items = entry.rstrip(b'\x00').split(b'\x00')
        assert re.fullmatch(b'[0-9a-f]{40}',rev) and len(items)%2==0
        changes = []
        for status,path in zip(items[::2],items[1::2]):
            flag = status.strip().decode('ascii')
            if flag not in ('M','A','D','T'):
                raise ValueError('Unexpected status '+flag)
            changes.append([flag,path.decode('utf8',errors='backslashreplace')])
        records.append([rev.decode(),int(seconds),changes])
    return list(reversed(records))


def collect(repo):
    start = perf_counter()
    base = slug(repo)
    target = SOURCE/(base+'.jsonl')
    meta = SOURCE/(base+'.json')
    if meta.exists():
        assert read(meta)['data']==sha(target)
        return read(meta)
    src = CACHE/(base+'.git')
    url = 'https://github.com/'+repo+'.git'
    try:
        if not src.exists():
            execute(['clone','--bare','--no-tags','--single-branch',f'--depth={DEPTH}','--filter=blob:none',
                     url,src.name],CACHE)
        assert execute(['config','--get','remote.origin.url'],src).stdout.decode().strip()==url
        assert execute(['config','--get','remote.origin.partialclonefilter'],src).stdout.strip()==b'blob:none'
        raw = execute(['log','-z','--format=%x1e%H%x00%ct','--name-status','--no-renames','--diff-merges=first-parent',
                       '--no-show-signature','--first-parent',f'--max-count={LIMIT+1}','HEAD'],src).stdout
        rows = decode(raw)
        assert len(rows)>1
        with target.open('x',encoding='utf8',newline='\n') as f:
            for row in rows[1:]:
                f.write(json.dumps(row,separators=(',',':'))+'\n')
        record = dict(repo=repo,url=url,done=now(),seconds=perf_counter()-start,head=rows[-1][0],
                      boundary=rows[0][0],n=len(rows)-1,data=sha(target))
        save(meta,record)
        print('ok',repo,record['n'],round(record['seconds'],1),flush=True)
        return record
    except Exception as err:
        detail = type(err).__name__
        if isinstance(err,subprocess.CalledProcessError):
            msg = err.stderr.decode(errors='replace')
            detail += ' '+str(err.returncode)+' '+next((token for token in
                ('timed out','HTTP 502','HTTP 503','HTTP 429','not found','TLS','reset','early EOF','resolve host')
                if token in msg),'git failure')
        print('failed',repo,detail,flush=True)
        return dict(repo=repo,failed=detail,seconds=perf_counter()-start)


def main():
    t = perf_counter()
    CACHE.mkdir(exist_ok=True,parents=True)
    path = RUN/'acquisition.json'
    if not path.exists():
        save(path,dict(locked=now(),code=sha(Path(__file__)),git=execute(['--version'],ROOT).stdout.decode().strip(),
                       policy=SETTINGS))
    assert read(path)['policy']==SETTINGS
    names = [r for part in GROUPS.values() for r in part]
    assert len(set(names))==len(names)
    with ThreadPoolExecutor(3) as pool:
        result = list(pool.map(collect,names))
    count = len(list(RUN.glob('attempt*.json')))
    save(RUN/f'attempt{count}.json',dict(done=now(),seconds=perf_counter()-t,results=result,
                                     code=sha(Path(__file__))))
    print('repositories',len(result),'failed',sum('failed' in r for r in result),flush=True)


if __name__=='__main__':
    assert __debug__
    main()
