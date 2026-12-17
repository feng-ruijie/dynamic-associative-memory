"""Store additional comparisons without overwriting any pre-specified scores."""
from pathlib import Path
from .fit import RUN, PREVIOUS, DEPLOY, ROOT, EXP, sha, read, now, save
from .ablate import OUT
from associative_memory import memory_bundle as mb, local_binding, episode_change

DEST = EXP/'return-controls-20261215.json'


def main():
    report = read(OUT/'ablation.json')
    sensitivity = read(OUT/'mix.json')
    eligibility = read(OUT/'eligibility.json')
    assert report['output']==sha(OUT/'retrieved.json') and eligibility['output']==sha(OUT/'eligibility.npz')
    assert sha(Path(__file__).with_name('eligibility.py'))==eligibility['script']
    assert sha(Path(__file__).with_name('sensitivity.py'))==sensitivity['script']
    assert sha(Path(__file__).with_name('ablate.py'))==report['script']
    files = list(OUT.glob('*.*'))+[Path(__file__),DEPLOY,Path(mb.__file__),Path(local_binding.__file__),
                                Path(episode_change.__file__)]
    files.extend(Path(__file__).with_name(k+'.py') for k in ['sensitivity','ablate','eligibility','build'])
    files.extend(RUN/'operator'/k for k in ('input.json','forecasts.json','labels.json','results.json','scored.json'))
    files.extend(PREVIOUS/k for k in ('test.forecast.npz','test.time.npz','test.npz','test.labels.json','results.json'))
    save(DEST,dict(status='complete',recorded=read(DEST)['recorded'] if DEST.exists() else now(),
          raw=OUT.relative_to(ROOT).as_posix(),retrieval=report,sensitivity=sensitivity,availability=eligibility,
          design='Retrospective, frozen predictions. Same cases as memory bundle and return-feedback studies. '
                 'The retrieval controls do not receive additional BF16 answers. No new independent population.',
          artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in files}))
    print(DEST.name,sha(DEST))


if __name__=='__main__':
    assert __debug__
    main()
