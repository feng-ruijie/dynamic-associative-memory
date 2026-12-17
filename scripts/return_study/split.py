"""Rebuild sessions including events without available text. No title or outcome fields."""
from collections import defaultdict
from functools import lru_cache
from hashlib import blake2b
from pathlib import Path
import json
from time import perf_counter

from scripts.session_return import corpus as c
from .paths import RUN, BASE, PREVIOUS, SPLITS, save, sha, read, now


@lru_cache(maxsize=200000)
def token(w):
    return int.from_bytes(blake2b(w.encode(), digest_size=8, person=b'cue-study').digest(),'big')


def assign(groups):
    # Connected components keep even many-to-many contributor/repository graphs disjoint.
    parents = {}
    def find(x):
        path = []
        while parents.setdefault(x, x) != x:
            path.append(x)
            x = parents[x]
        for node in path:
            parents[node] = x
        return x
    for u, r in groups:
        a, b = find('u'+u), find('r'+r)
        parents[max(a,b)] = min(a,b)
    mapping = {}
    for u, r in groups:
        root = find('u'+u)
        assert root == find('r'+r)
        n = int(c.opaque('return-component-dec15',root),16) % 100
        mapping[u,r] = (SPLITS[0] if n < 45 else SPLITS[1] if n < 62 else SPLITS[2], root)
    return mapping


def main():
    start = perf_counter()
    a, b = set(), set()
    exclude = {}
    for p in [PREVIOUS/'dev.evaluation.json', PREVIOUS/'hold.evaluation.json', BASE/'reserve/hold.evaluation.json']:
        exclude[str(p.relative_to(c.ROOT).as_posix())] = sha(p)
        for row in read(p):
            a.add(row['user'])
            b.add(row['repo'])
    groups = defaultdict(list)
    total = retained = 0
    for i, task, kind, user, repo, ts, channel, msg in c.records():
        total += 1
        if not (user and repo and task and ts and kind == 'user'):
            continue
        u, r = c.opaque('actor',user), c.opaque('repository',repo.casefold())
        if u in a or r in b:
            continue
        retained += 1
        words = tuple(token(w) for w in c.terms(msg or ''))
        groups[u,r].append((ts,int(i),c.opaque('task',task),channel or 'unknown',words))
    # Include all workspaces with a choice between known tasks, even when no return follows.
    def enough(visits):
        seen = set()
        for row in sorted(visits, key=lambda x:x[0]):
            if len(seen) >= 2:
                return True
            seen.add(row[2])
        return False
    groups = {k:v for k,v in groups.items() if enough(v)}
    assignment = assign(groups)
    files = {}
    actors, repos = set(), set()
    for split in SPLITS:
        f = RUN/(split+'.jsonl')
        n = visits = 0
        users, projects, components = set(), set(), set()
        with f.open('x', encoding='utf8', newline='\n') as out:
            for (u,r), rows in sorted(groups.items()):
                part, comp = assignment[u,r]
                if part != split:
                    continue
                users.add(u)
                projects.add(r)
                components.add(comp)
                origin = min(t[0] for t in rows)
                history = [[t-origin,*event] for t,*event in rows]
                out.write(json.dumps(dict(user=u, repo=r, cluster=comp, history=history),
                                     separators=(',',':'))+'\n')
                n += 1
                visits += len(rows)
        assert users.isdisjoint(a|actors) and projects.isdisjoint(b|repos)
        actors.update(users)
        repos.update(projects)
        files[split] = dict(workspaces=n, visits=visits, users=len(users), repos=len(projects),
                            components=len(components), sha256=sha(f))
        print(split, files[split], flush=True)
    save(RUN/'split.json',dict(revision=c.REV, release=sha(PREVIOUS/'release.json'), rows=total,
         exclusion=exclude, retained_before_min_size=retained, groups=files, seconds=perf_counter()-start,
         script=sha(Path(__file__)), done=now(),
         policy='Discard every actor or repo used in any earlier session evaluation or training. '
         'Hash connected components 45/17/38. Preserve missing text as empty and repeated requests. '
         'No title, generated reply, artifact ID, branch, PR, outcome, or event payload used.'))
    

if __name__ == '__main__':
    assert __debug__
    main()
