"""Run the same two previously frozen predictors under all delivery conditions."""
from pathlib import Path
from associative_memory import return_policy as rp, activity_router as ar
from .design import CONDITIONS
from .sample import RUN, sha, read, save, now


def main():
    assert sha(ar.CONFIG)==ar.DIGEST
    for part,regimes in CONDITIONS.items():
        design = read(RUN/(part+'.design.json'))
        files = design['files']
        for p in [Path(__file__).with_name('predict.py'),Path(rp.__file__),ar.CONFIG]:
            files[p.name] = sha(p)
        path = RUN/(part+'.lock.json')
        save(path,dict(files=files,conditions=regimes,n=design['n'],done=now(),
                       inputs=sha(RUN/(part+'.design.json')),labels=design['labels']))
        print(part,sha(path))


if __name__=='__main__':
    main()
