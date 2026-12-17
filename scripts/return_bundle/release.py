"""Index the deployment replay, confidence correction and decision-cost analysis."""
from pathlib import Path
from .fit import ROOT,EXP,sha,save,read,now
from .longitudinal import LONG
from .integration import OUT
from .demo import example, build
from associative_memory import continual_planner as planner

DEST = EXP/'return-journal-20261215.json'


def main():
    source = read(OUT/'journal.meta.json')
    assert source['source']==sha(LONG/'results.json')
    assert source['output']==sha(OUT/'journal.json')
    assert source['config']==sha(planner.MODEL)==planner.MODEL_HASH
    assert source['planner']==sha(Path(planner.__file__))
    assert read(OUT/'tradeoff.json')['script']==sha(Path(__file__).with_name('tradeoff.py'))
    assert read(OUT/'effects.json')['script']==sha(Path(__file__).with_name('effects.py'))
    assert source['code']==sha(Path(__file__).with_name('integration.py'))
    demo = OUT/'walkthrough.json'
    if not demo.exists():
        save(demo,dict(worlds=[build(0),build(1)],outputs=example(),
                       note='Illustration using the earlier complete scorer. Both planners checked in tests.'))
    tests = (OUT/'tests.log').read_text(encoding='utf8')
    assert 'Ran 202 tests' in tests and tests.strip().endswith('OK')
    files = list(OUT.glob('*.*'))+[planner.MODEL,Path(__file__)]
    files += [Path(__file__).with_name(k+'.py') for k in ('integration','effects','tradeoff','demo')]
    files += [ROOT/'associative_memory'/(k+'.py') for k in
              ('continual_planner','context_planner','task_journal','task_resume','confirmation','binding_confidence')]
    files += [ROOT/'tests'/('test_'+k+'.py') for k in
              ('binding_feedback','continual_planner','recall_policy','return_study')]
    files += [LONG/k for k in ['results.json','labels.json','forecasts.gz','online.json','prefixes.gz']]
    saved = read(DEST)['recorded'] if DEST.exists() else now()
    payload = dict(recorded=saved,status='complete',source=source,raw=OUT.relative_to(ROOT).as_posix(),
         effect=read(OUT/'effects.json'),tradeoffs=read(OUT/'tradeoff.json'),unit_tests=202,
         limits='Same 800 synthetic histories as the stream experiment. Secondary diagnostics only. '
                'No tool launched. A confirmation ticket maps to the first independently logged accepted visit. '
                'Earlier unrecognized or tied predictions are skipped by deployment calibration.',
         artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))})
    save(DEST,payload)
    print(DEST.name,sha(DEST))


if __name__=='__main__':
    assert __debug__
    main()
