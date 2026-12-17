"""Replication on new repositories. Never alter the original acquisition receipts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import sys
from . import collect,prepare
from .collect import ROOT,sha,read,save,now
from .train import MODELS

EXTRA = [
    'psf/black','pandas-dev/pandas','scipy/scipy','huggingface/transformers','dask/dask',
    'scrapy/scrapy','tiangolo/sqlmodel','streamlit/streamlit','mkdocs/mkdocs','pytest-dev/pluggy',
    'rust-lang/cargo','rust-lang/rustfmt','clap-rs/clap','rust-lang/book','serde-rs/json',
    'facebook/react','sveltejs/svelte','webpack/webpack','pnpm/pnpm','mermaid-js/mermaid',
    'redis/redis','neovim/neovim','jqlang/jq','curl/curl','grafana/loki','prometheus/prometheus',
    'go-gitea/gitea','golang/go']
MORE = ROOT/'runs/companion-novelty-20261215'
SOURCE = MORE/'source'
SOURCE.mkdir(exist_ok=True,parents=True)


def acquire():
    t = perf_counter()
    manifest = MORE/'acquisition.json'
    assert set(EXTRA).isdisjoint(k for v in collect.GROUPS.values() for k in v)
    if not manifest.exists():
        save(manifest,dict(locked=now(),groups=EXTRA,script=sha(Path(__file__)),
            limit=collect.LIMIT,depth=collect.DEPTH,git_policy=collect.SETTINGS['access'],
            scope='Additional evaluation only. Workspaces disjoint from the previous forty repositories. '
                  'No score-based replacements. Retry transport failures only.'))
    else:
        assert read(manifest)['groups']==EXTRA
    prior = collect.SOURCE
    try:
        collect.SOURCE = SOURCE
        with ThreadPoolExecutor(3) as pool:
            entries = list(pool.map(collect.collect,EXTRA))
    finally:
        collect.SOURCE = prior
    save(MORE/f'acquisition-attempt-{len(list(MORE.glob("acquisition-attempt-*")))}.json',
        dict(results=entries,seconds=perf_counter()-t,done=now(),code=sha(Path(collect.__file__))))
    print('ready',sum('failed' not in item for item in entries),'of',len(EXTRA))


def build():
    assert all((SOURCE/(collect.slug(k)+'.json')).exists() for k in EXTRA)
    old = prepare.RUN,prepare.SOURCE,prepare.GROUPS
    try:
        prepare.RUN,prepare.SOURCE,prepare.GROUPS = MORE,SOURCE,{'fresh':EXTRA}
        prepare.build('fresh')
    finally:
        prepare.RUN,prepare.SOURCE,prepare.GROUPS = old


if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='acquire':
        acquire()
    elif sys.argv[1]=='build':
        build()
