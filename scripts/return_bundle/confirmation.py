"""New full 384-job control, selected for matched daily capping after initial path scoring."""
from hashlib import sha256
from random import Random
from pathlib import Path
from time import perf_counter
from .matched_path import DEST,OUT
from .paths import SYS,ROLES,SEED,message
from .fit import save,sha,now,read
from scripts.return_study.seal import seal


def main():
    t = perf_counter()
    jobs = []
    links = []
    src = read(OUT/'input.json')
    decisions = read(DEST/'paths.json')
    for row,decision in zip(src,decisions,strict=True):
        assert row['key']==decision['key']
        job = sha256((row['key']+'dedicated-control').encode()).hexdigest()[:20]
        ids = dict(zip(ROLES,decision['chosen']['decay_daily'],strict=True))
        jobs.append(dict(key=job,user=message(row['inputs'],ids)))
        links.append(dict(key=row['key'],method='decay_daily',job=job))
    assert len(jobs)==384
    Random(SEED+11).shuffle(jobs)
    save(DEST/'jobs.json',dict(system=SYS,tasks=jobs))
    save(DEST/'evidence.json',links)
    save(DEST/'setup.json',dict(questions=len(jobs),calls=len(jobs),done=now(),seconds=perf_counter()-t,
            code=sha(Path(__file__)),primary='Separate post-hoc readout. Fixed original retention .80 and '
            'identical daily capping rule. Fresh first response for every case regardless of earlier results. '
            'No replacements or averaging with initial six arms. Same BF16 model, system and JSON scoring.',
            hashes={k:sha(DEST/k) for k in ('paths.json','jobs.json','evidence.json','summary.json')}))
    seal(DEST)


if __name__=='__main__':
    main()
