from scripts.session_return.corpus import RUN as PREVIOUS, ROOT, save, sha, read, now, DAY

BASE = ROOT / 'runs/adaptive-association-20261215'
RUN = ROOT / 'runs/return-study-20261215'
RUN.mkdir(exist_ok=True)
EXP = ROOT / 'benchmarks/reproduction/experiments'
SPLITS = ('train','validation','test')


def receipt(p, obj):
    """Record a single immutable result, tolerating only timing differences on recheck."""
    if p.exists():
        saved = read(p)
        for key in ('done', 'seconds'):
            if key in obj:
                obj[key] = saved[key]
    save(p, obj)
