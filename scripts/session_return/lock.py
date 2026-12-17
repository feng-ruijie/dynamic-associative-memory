"""Freeze the comparator set before matching to any holdout labels."""
from pathlib import Path
import tarfile
from .corpus import RUN,ROOT,read,sha,save,now
from associative_memory import session_recall as sr


def lock():
    linear=read(RUN/'fit.json')
    trees=read(RUN/'boost.json')
    assert linear['model']==trees['engine']==sha(Path(sr.__file__))
    dimensions={'content':len(sr.CONTENT),'frequency':len(sr.CONTENT+sr.FREQUENCY),'dynamic':len(sr.ALL)}
    heads={}
    scores={}
    for mode,n in dimensions.items():
        chosen=next(r for r in trees['results'][mode] if r['depth']==4)
        assert chosen['terminal_hits']==max(r['terminal_hits'] for r in trees['results'][mode])
        heads[mode]=dict(columns=n,model='tree',params=chosen['params'])
        z=linear['results'][mode]
        heads[mode+'_linear']=dict(columns=n,model='linear',params=z['params'])
        scores[mode]={k:chosen[k] for k in ('hits','terminal_hits','switch_hits','terminal_nll')}
    save(RUN/'heads.json',heads)
    assert read(RUN/'hold.features.json')['features']==sha(RUN/'hold.design.npz')
    sources={p.name:p for p in [RUN/'heads.json',RUN/'hold.design.npz',
                                Path(__file__).with_name('predict.py'),Path(__file__).with_name('nonlinear.py')]}
    protocol=dict(registered=now(),dataset=sha(RUN/'split.json'),features=list(sr.ALL),
          code=sha(Path(sr.__file__)),boundary=dimensions['frequency'],development=scores,
          development_fits={p:sha(RUN/p) for p in ('fit.json','boost.json')},
          hashes={k:sha(p) for k,p in sources.items()},
          primary='Terminal eligible return per owner/repository. Dynamic vs strongest unbound control on '
                  'development terminal accuracy (frequency, depth 4). Same feature budgets and learner settings. '
                  'Exact task ID, percentage points and paired 95% intervals, resample repositories; '
                  'also by owner. Do not substitute a better-scoring method based on holdout performance.',
          evaluation='Only earlier observations from this same user and repository. No future outcomes available. '
                     'Natural interruptions. Primary fixed before scoring; other endpoints descriptive. Note the '
                     'closed set and terminal sampling. The current session creation channel is known, not the actual task.',
          controls='Text with recency; same plus counts and decay; dynamic adds elicited associations of cues, '
                   'channels and transitions. Shuffled permutes only the additional link features within each prefix. '
                   'One fixed draw. Also report last, most frequent, closest text and linear alternatives.',
          secondary='Rolling, switched, stayed, short (<=10 terms), short non-verbatim, prior gap >=1 day '
                    'and >=7 days, no literal repeat, API vs other event. Same-task repeats retained. '
                    'Report retained actor count and coverage, do not treat repeated turns as independent.',
          seed=20261215,bootstrap=10000)
    if (RUN/'locked.json').exists():
        protocol['registered']=read(RUN/'locked.json')['registered']
    save(RUN/'locked.json',protocol)
    archive=RUN/'numeric.tar'
    if not archive.exists():
        with tarfile.open(archive,'x') as t:
            for f,p in sources.items():
                t.add(p,arcname=f)
            t.add(RUN/'locked.json',arcname='locked.json')
    print(sha(RUN/'locked.json'),sha(archive),archive.stat().st_size)


if __name__=='__main__':
    lock()
