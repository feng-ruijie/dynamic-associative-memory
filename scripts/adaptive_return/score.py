"""Offline paired analysis. Read labels only after checking frozen predictions."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import numpy as np

from associative_memory import adaptive as a, session_recall as sr
from scripts.session_return.report import ci
from .paths import RUN, PRIOR, STAGE, now, sha, read, save

FROZEN = '772ca22cff4deb8b377de103876bcfb0584e13827a114870344ee440315f56b6'


def score(part, folder, lock):
    receipt = read(RUN/f'{part}.receipt.json')
    assert receipt['lock'] == FROZEN
    for key, suffix in [('predictions', ''), ('weights', '.weights'), ('votes', '.votes')]:
        assert sha(RUN/f'{part}{suffix}.npy') == receipt[key]
    pred = np.load(RUN/f'{part}.npy', allow_pickle=False)
    w = np.load(RUN/f'{part}.weights.npy', allow_pickle=False)
    votes = np.load(RUN/f'{part}.votes.npy', allow_pickle=False)
    names = receipt['methods']
    assert np.allclose(w.sum(axis=1), 1.)
    assert np.all(w.std(axis=0) > 0)
    assert sha(folder/'hold.design.npz') == lock['inputs'][part]['hold.design.npz']
    assert sha(folder/'hold.evaluation.json') == lock['inputs'][part]['hold.evaluation.json']
    with np.load(folder/'hold.design.npz', allow_pickle=False) as z:
        sizes = z['sizes'].astype(int)
    starts = np.cumsum(sizes)-sizes
    assert np.allclose(np.add.reduceat(votes, starts, axis=0), 1., atol=2e-6)
    assert pred.shape == (len(sizes), len(names)) and np.all((pred >= 0) & (pred < sizes[:, None]))
    if part == 'regression':
        old = np.load(PRIOR/'predictions.npy', allow_pickle=False)
        verified = read(PRIOR/'verified.json')
        assert verified['results'] == sha(PRIOR/'predictions.npy')
        for k in ('dynamic', 'frequency', 'latest', 'text'):
            col = verified['methods'].index('raw_best' if k == 'text' else k)
            assert np.array_equal(old[:, col], pred[:, names.index(k)])
    rows = read(folder/'hold.evaluation.json')
    assert np.array_equal(sizes, [r['choices'] for r in rows])
    y = np.array([r['answer'] for r in rows])
    truth = (pred == y[:, None]).astype('int8')
    adaptive = truth[:, names.index('adaptive')]
    repos = {r['repo'] for r in rows}
    actors = {r['user'] for r in rows}
    workspaces = {(r['repo'], r['user']) for r in rows}
    dev = read(PRIOR/'dev.evaluation.json')
    assert not actors.intersection(r['user'] for r in dev)
    assert not repos.intersection(r['repo'] for r in dev)
    assert all((int(r, 16) % 4 == 0) == (part == 'reserve') for r in repos)
    compare = read(PRIOR/'hold.evaluation.json') if part == 'reserve' else []
    assert not repos.intersection(r['repo'] for r in compare)
    results = {}
    for group, select in {
        'rolling': lambda r: True, 'last': lambda r: r['terminal'],
        'switch': lambda r: r['switched'], 'stay': lambda r: not r['switched'],
        'short': lambda r: r['n_terms'] <= 10, 'short_switch': lambda r: r['n_terms'] <= 10 and r['switched'],
        'short_no_exact': lambda r: r['n_terms'] <= 10 and r['no_exact'],
        'day': lambda r: r['gap'] >= sr.DAY, 'week': lambda r: r['gap'] >= 7*sr.DAY,
        'no_exact': lambda r: r['no_exact'], 'api': lambda r: r['channel'] == 'api_call_received',
        'other': lambda r: r['channel'] != 'api_call_received'
    }.items():
        keep = np.array([select(r) for r in rows])
        subset = [r for r in rows if select(r)]
        if not subset:
            continue
        methods = {}
        for i, key in enumerate(names):
            v = truth[keep, i]
            d = adaptive[keep]-v
            item = dict(hits=int(v.sum()), accuracy_pct=float(100*v.mean()), gain_pp=float(100*d.mean()),
                        wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                        changed=int((pred[keep, i] != pred[keep, names.index('adaptive')]).sum()))
            if (key in ('dynamic', 'fixed', 'shuffled') and group in ('rolling','last','short','switch','stay')):
                item['repo'] = ci(subset, d, 'repo')
                if group == 'rolling':
                    item['user'] = ci(subset, d, 'user')
            methods[key] = item
        results[group] = dict(n=len(subset), methods=methods,
                              mean_weights=dict(zip(a.EXPERTS, w[keep].astype(float).mean(axis=0).tolist())))
        print(part, group, len(subset), *[methods[k]['hits'] for k in ('dynamic','fixed','adaptive')],
              np.round(methods['dynamic'].get('repo', {}).get('interval_points', []), 3), flush=True)
    # Check concentration and equal-workspace sensitivity without changing selection.
    by_repo, by_space, counts = Counter(), Counter(), Counter()
    for r, delta in zip(rows, adaptive-truth[:, names.index('dynamic')], strict=True):
        by_repo[r['repo']] += int(delta)
        key = (r['repo'], r['user'])
        by_space[key] += int(delta)
        counts[key] += 1
    return dict(rows=len(rows), workspaces=len(workspaces), actors=len(actors), repos=len(repos),
        actors_also_in_prior_eval=len(actors.intersection(r['user'] for r in compare)) if compare else None,
        top_repo_net=max(by_repo.values()), worst_repo_net=min(by_repo.values()),
        equal_workspace_gain_pp=100*float(np.mean([by_space[k]/counts[k] for k in counts])),
        weight_p05_p50_p95=np.percentile(w, [5,50,95], axis=0).tolist(), groups=results)


def main():
    t = perf_counter()
    assert sha(RUN/'locked.json') == FROZEN
    lock = read(RUN/'locked.json')
    remote = read(RUN/'remote.json')
    local = read(RUN/'regression.receipt.json')
    assert remote['remote'] and all(remote[k] == local[k] for k in
            ('rows', 'methods', 'lock', 'predictions', 'weights', 'votes'))
    assert sha(RUN/'remote.log') == '54e4134ba1a21e213dc766b3836aa5f664ba63456421519dd301d6fbf6e118d3'
    assert sha(RUN/'remote.json') == 'de062b14192cf764aa59a91e4193ba1059a29f676e9be68710a90e9fc260c26d'
    result = {part: score(part, folder, lock) for part, folder in [('reserve', STAGE), ('regression', PRIOR)]}
    f = RUN/'scores.json'
    timing = dict(seconds=perf_counter()-t, completed=now())
    if f.exists():
        timing = read(f)['timing']
    save(f, dict(result=result, timing=timing, lock=FROZEN, script=sha(Path(__file__))))


if __name__ == '__main__':
    assert __debug__
    main()
