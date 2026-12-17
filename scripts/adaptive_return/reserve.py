"""Recover previously excluded workspaces. No task forecasts or model fitting here."""
from collections import defaultdict
from functools import lru_cache
from hashlib import blake2b
import json
from pathlib import Path
from time import perf_counter

from scripts.session_return import corpus as c, features
from .paths import PRIOR, STAGE, save, read, sha, now


@lru_cache(maxsize=200000)
def token(term):
    return int.from_bytes(blake2b(term.encode(), digest_size=8, person=b'cue-study').digest(), 'big')


def extract():
    started = perf_counter()
    split = read(PRIOR / 'split.json')
    path = PRIOR / 'dev.history.jsonl'
    assert sha(path) == split['groups']['dev']['sha256']
    dev = [json.loads(line) for line in path.open(encoding='utf8')]
    train_actors = {r['actor'] for r in dev}
    train_repos = {r['repo'] for r in dev}
    groups, seen_outside = defaultdict(list), set()
    for i, task, kind, user, repo, ts, channel, msg in c.records():
        if not (user and repo and task and ts and msg and kind == 'user'):
            continue
        words = c.terms(msg)
        if not words:
            continue
        r, u = c.opaque('repository', repo.casefold()), c.opaque('actor', user)
        if int(r, 16) % 4:
            seen_outside.add(u)
        else:
            groups[r, u].append((ts, int(i), c.opaque('task', task), channel or 'unknown',
                                 tuple(map(token, words))))
    assert not train_actors & seen_outside
    STAGE.mkdir(exist_ok=True)
    history = STAGE / 'hold.history.jsonl'
    excluded = overlap = n = workspaces = 0
    with history.open('x', encoding='utf8') as out:
        for (repo, user), visits in sorted(groups.items()):
            if user not in seen_outside:
                continue
            excluded += 1
            if repo in train_repos:
                overlap += 1
                continue
            count = sum(1 for _ in c.examples(visits))
            if count:
                n += count
                workspaces += 1
                origin = min(v[0] for v in visits)
                row = dict(repo=repo, actor=user, history=[[v[0]-origin, *v[1:]] for v in visits])
                out.write(json.dumps(row, separators=(',', ':')) + '\n')
    assert excluded == split['groups']['dev']['counts']['excluded_cross_actor_groups']
    meta = dict(counts=dict(n=n, workspaces=workspaces), sha256=sha(history))
    save(STAGE / 'split.json', dict(groups={'hold': meta}, source=c.REV, policy=c.POLICY,
         prior_split=sha(PRIOR/'split.json'), extracted=now(), seconds=perf_counter()-started,
         cross_actor_groups=excluded, removed_train_repo_groups=overlap, script=sha(Path(__file__)),
         selection='Previously excluded actors in bucket 0, excluding all eligible development repositories.'))
    print(meta, 'train repo overlap removed', overlap, flush=True)


def run():
    if not (STAGE / 'split.json').exists():
        extract()
    # Reuse the original prefix and shuffle implementation in an isolated directory.
    old = features.RUN
    try:
        features.RUN = STAGE
        features.collect('hold')
    finally:
        features.RUN = old


if __name__ == '__main__':
    assert __debug__
    run()
