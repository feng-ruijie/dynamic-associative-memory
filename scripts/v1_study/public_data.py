"""Prospective replication, with frozen models and additional repositories."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from associative_memory import companion, companion_memory, companion_transfer, peer_recall, return_policy
from scripts.companion_study import collect,extension,cohort,prepare,cold,strength_run,predict
from .common import ROOT,RUN,now,sha,read,save,files

OUT=RUN/'public'
SOURCE=OUT/'source'
SOURCE.mkdir(parents=True,exist_ok=True)
REPOS=('python/cpython','pypa/pip','jupyterlab/jupyterlab','bokeh/bokeh','tox-dev/tox','celery/celery',
       'encode/django-rest-framework','jupyter/nbconvert','python-poetry/poetry-core','microsoft/TypeScript',
       'nestjs/nest','yarnpkg/berry','nuxt/nuxt','angular/angular','astropy/astropy','docker/compose',
       'hashicorp/terraform','Homebrew/brew','rails/rails','laravel/framework','symfony/symfony',
       'rust-lang/rust-clippy','denoland/deno','rust-lang/mdBook')
HISTORY=collect.RUN
STRENGTH=ROOT/'runs/companion-strength-20261215'
COLD=cohort.OUT
HEADS={
    **{k:HISTORY/(k+'.trees.json') for k in ('direct','binary','cohort','complete')},
    **{k:STRENGTH/(k+'.trees.json') for k in ('occurrences','days','decay','decay_days')},
    'sibling':extension.MORE/'sibling.trees.json','cold':COLD/'heads.json'}


def main():
    t=perf_counter()
    earlier={s.lower() for z in [*collect.GROUPS.values(),extension.EXTRA,cohort.TEST] for s in z}
    assert len(REPOS)==len(set(REPOS))==24 and earlier.isdisjoint(k.lower() for k in REPOS)
    sources=[Path(m.__file__) for m in (collect,prepare,cold,predict,strength_run,companion,companion_memory,
             companion_transfer,peer_recall,return_policy)]
    inputs=files([Path(__file__),*sources,*HEADS.values(),companion_memory.CONFIG])
    assert sha(companion_memory.CONFIG)==companion_memory.DIGEST
    policy=OUT/'registered.json'
    if not policy.exists():
        save(policy,dict(registered=now(),urls=['https://github.com/'+k for k in REPOS],
          repositories=REPOS,earlier_repositories=len(earlier),history=collect.SETTINGS,
          inputs=inputs,mode='No training and no changes to the frozen rankers. Same first-parent windows, '
          'old and newly added file seed samplers as the earlier two tests. Each experiment scores existing '
          'partners only for its primary analysis; unknown and singleton denominators are separate. '
          'Complete all enrollments when transport permits, no score-based removal or replacement.',
          primary=['Known anchor: compare binary prior-pair presence to that same model with one count feature.',
                   'New anchor: contrast transfer vs static on identical expanded candidates.'],
          metric='Per-project mean Hit@3 among previously visible partners. Show all nonempty eligible projects, '
                 'paired 10000-draw project bootstrap seed 20261215. Both primary hypotheses fixed before access. '
                 'Show unadjusted 95% and Bonferroni 97.5% intervals.',
          secondary='Hit@1, recall@3, current deployed heads, code-to-code only, no previous pairing, '
                    'multiple possible partners, changes with at most four partners, no eligible partner false positives.',
          scope='A co-change proxy, not evidence of a human conversational preference. Only known public projects. '
                'No checkout, source execution or publication of repository contents.'))
    prior=read(policy)
    assert prior['inputs']==inputs and prior['repositories']==list(REPOS)
    tmp=collect.SOURCE
    collect.CACHE.mkdir(parents=True,exist_ok=True)
    try:
        collect.SOURCE=SOURCE
        with ThreadPoolExecutor(2) as pool:
            records=list(pool.map(collect.collect,REPOS))
    finally:
        collect.SOURCE=tmp
    log=OUT/f"attempt-{len(list(OUT.glob('attempt-*.json')))}.json"
    save(log,dict(done=now(),seconds=perf_counter()-t,results=records,policy=sha(policy)))
    print(len(records),[r['repo'] for r in records if 'failed' in r],flush=True)


if __name__=='__main__':
    assert __debug__
    main()
