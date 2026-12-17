"""Record comparisons before scoring any test projects."""
from pathlib import Path
from associative_memory import companion as cp, return_policy as rp
from .collect import RUN,GROUPS,read,sha,save,now
from .train import MODELS


def main():
    validation = read(RUN/'dev.json')
    files = [Path(__file__).with_name('predict.py'),Path(rp.__file__),RUN/'test.npz']
    for key in MODELS:
        path = RUN/(key+'.trees.json')
        assert sha(path)==read(RUN/(key+'.training.json'))['output']
        files.append(path)
    info=read(RUN/'test.design.json')
    assert sha(RUN/'test.npz')==info['matrix']
    assert sha(Path(cp.__file__))==info['core']
    obj = dict(registered=now(),fields=list(cp.FIELDS),binding_start=len(cp.DIRECT),models=list(MODELS),
        files={p.name:sha(p) for p in files},labels=info['labels'],acquisition=sha(RUN/'acquisition.json'),
        validate=sha(RUN/'dev.json'),code=sha(Path(__file__)),projects=len(GROUPS['test']),
        population='At most 1400 latest first-parent commits per project. First 200 warm-up commits. '
          'Query after at least ten active paths, one uniformly hash-chosen previously edited path '
          'among non-deletions. Input includes only the selected path and prior changes. '
          'Retain at most 512 events, ignore commits with more than 30 nondeleted files, remove deleted '
          'identities on observation. Candidate set up to 72 paths, union of recent/popular, lexical, '
          'direct historical and two-hop neighbors, identical across methods.',
        primary='Macro Hit@3 (any existing companion in first three) averaged equally across the 24 test '
          'repositories for cases having at least one companion in the prefix. Compare complete vs '
          'direct and vs cohort (same trained capacity, unordered co-use). Include matched decay and '
          'sequence as planned controls. Paired repository bootstrap 10000 draws seed 20261215.',
        secondary='Hit@1, recall@3, full recovery of eligible companions, no prior link, associated tests, '
          'macro and pooled. All code and configuration file types retained. Open evaluation with singletons '
          'and unseen companions at one suggestion per query when predicted confidence > .5. '
          'A co-edit is a proxy for task association, never an instruction to edit any file.',
        caution='The six validation repositories were inspected prior to registration. Cohort was the '
          'strongest validation Hit@3; matched the strongest validation Hit@1. '
          'Binary labels denote observed file co-editing. Unobserved alternatives may also be useful.',
        reader_sample='Independently sample up to 40 known-return cases per held project by commit hash '
          'before prediction. Evaluate candidate-order-only baselines and a separate reader study. '
          'Never filter on which candidate or ranking was correct.')
    save(RUN/'lock.json',obj)
    print(sha(RUN/'lock.json'))


if __name__=='__main__':
    assert __debug__
    main()
