"""Score anonymous numerical tables without opening labels."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import sys

import numpy as np

if __package__:
    from associative_memory import adaptive as a
else:
    import adaptive as a


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def run(root, name, data, heads, remote=False):
    begin = perf_counter()
    lock = json.loads((root/'locked.json').read_bytes())
    files = {key: root/key for key in lock['hashes']}
    files.update({'adaptive.py': Path(a.__file__), 'predict.py': Path(__file__), 'heads.json': heads})
    assert all(sha(p) == lock['hashes'][key] for key, p in files.items())
    assert sha(data) == lock['inputs'][name]['hold.design.npz']
    if remote:
        assert not list(root.glob('*.evaluation.json')) and not list(root.glob('*.history.jsonl'))
    policy = json.loads(files['policy.json'].read_bytes())
    models = json.loads(heads.read_bytes())
    cols = lock['columns']
    trees = {k: (models[k]['columns'], models[k]['params']) for k in ('frequency', 'dynamic')}
    trees['return'] = len(cols), json.loads(files['return.json'].read_bytes())
    with np.load(data, allow_pickle=False) as z:
        sizes = z['sizes'].astype(int)
        x = z['X']
        permuted = z['permuted']
    starts = np.cumsum(sizes)-sizes

    def top(values):
        return a.winners(values, starts, sizes)-starts

    regular, w, votes = a.predict(x, sizes, cols, trees, policy['adaptive'])
    assert np.allclose(np.add.reduceat(votes, starts, axis=0), 1.)
    fixed = a.weights(np.zeros((1, len(a.SIGNALS))), policy['fixed'])[0]
    assert not np.any(policy['fixed']['coef'])
    agents = {k: top(votes[:, i]) for i, k in enumerate(a.EXPERTS)}
    agents['fixed'] = top((votes*fixed).sum(axis=1))
    agents['adaptive'] = top(regular)
    x[:, lock['boundary']:] = permuted
    alt, _, other = a.predict(x, sizes, cols, trees, policy['adaptive'])
    assert np.array_equal(votes[:, :3], other[:, :3])
    agents['shuffled'] = top(alt)
    assert all(np.all((v >= 0) & (v < sizes)) for v in agents.values())
    result = np.column_stack(list(agents.values())).astype('int8')
    output = root/(name+'.npy')
    weights = root/(name+'.weights.npy')
    evidence = root/(name+'.votes.npy')
    for path, value in [(output, result), (weights, w.astype('<f4')), (evidence, votes.astype('<f4'))]:
        with path.open('xb') as f:
            np.save(f, value, allow_pickle=False)
    receipt = dict(date=datetime.now().astimezone().isoformat(), rows=len(sizes), methods=list(agents),
                   seconds=perf_counter()-begin, remote=remote, lock=sha(root/'locked.json'),
                   predictions=sha(output), weights=sha(weights), votes=sha(evidence),
                   cpu=True, python=sys.version.split()[0], numpy=np.__version__, llm_calls=0,
                   api_cny=0, input_tokens=0, output_tokens=0)
    with (root/(name+'.receipt.json')).open('x', encoding='utf8') as f:
        json.dump(receipt, f)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    assert __debug__
    if __package__:
        from .paths import PRIOR, RUN, STAGE
        for part, path in [('reserve', STAGE), ('regression', PRIOR)]:
            run(RUN, part, path/'hold.design.npz', PRIOR/'heads.json')
    else:
        dest = Path(sys.argv[1]).resolve()
        run(dest, 'regression', dest/'hold.design.npz', dest/'heads.json', True)
