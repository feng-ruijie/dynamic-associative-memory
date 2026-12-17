"""Independent candidate-discovery evaluation on a further group of public projects."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from pathlib import Path
import sys
from . import collect,extension
from .collect import ROOT,sha,save,read,now,slug

OUT=ROOT/'runs/companion-discovery-20261215'
SOURCE=OUT/'source'
SOURCE.mkdir(exist_ok=True,parents=True)
TEST=['python-attrs/attrs','pypa/packaging','pylint-dev/pylint','ipython/ipython','sqlalchemy/sqlalchemy',
      'sqlfluff/sqlfluff','pallets/werkzeug','tqdm/tqdm','fastapi/full-stack-fastapi-template',
      'nushell/nushell','biomejs/biome','starship/starship','tauri-apps/tauri','rust-lang/rust-analyzer',
      'solidjs/solid','storybookjs/storybook','reduxjs/redux-toolkit','nodejs/node','apache/echarts',
      'go-task/task','goharbor/harbor','grpc/grpc-go','etcd-io/etcd','git/git']


def main():
    t=perf_counter()
    lock=OUT/'enrollment.json'
    assert set(TEST).isdisjoint(r for v in collect.GROUPS.values() for r in v)
    assert set(TEST).isdisjoint(extension.EXTRA)
    if not lock.exists():
        save(lock,dict(items=TEST,depth=collect.DEPTH,limit=collect.LIMIT,
             mechanism='Use Git metadata only. Repeat transport failures with the same projects. '
             'No catalog overlaps with earlier train, validation or scored repositories.',
             done=now(),script=sha(Path(__file__))))
    assert read(lock)['items']==TEST
    prior=collect.SOURCE
    try:
        collect.SOURCE=SOURCE
        with ThreadPoolExecutor(2) as pool:
            statuses=list(pool.map(collect.collect,TEST))
    finally:
        collect.SOURCE=prior
    name=OUT/f'attempt{len(list(OUT.glob("attempt*.json")))}.json'
    save(name,dict(results=statuses,done=now(),seconds=perf_counter()-t,script=sha(Path(collect.__file__))))
    print('completed',sum('failed' not in s for s in statuses),'of',len(statuses))


if __name__=='__main__':
    main()
