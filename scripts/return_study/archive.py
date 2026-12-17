"""Verify and archive separate tasks without merging populations or scores."""
from pathlib import Path
import sys
from .paths import ROOT, RUN, PREVIOUS, BASE, EXP, sha, read, save, now
from .audit import LOCK,validate
from .grade import read_answers

SRC = Path(__file__).parent
CORE = ROOT/'associative_memory'


def publish(name,files,payload):
    out = EXP/(name+'-20261215.json')
    stamp = read(out)['recorded'] if out.exists() else now()
    files = sorted(set(files+[Path(__file__),SRC/'paths.py']))
    artifacts = {p.relative_to(ROOT).as_posix():sha(p) for p in files}
    save(out,dict(recorded=stamp,status='complete',artifacts=artifacts,**payload))
    print(out.name,len(artifacts),sha(out))


def real():
    validate(check=True)
    results = read(RUN/'results.json')
    lock = read(RUN/'context.lock.json')
    assert results['lock']==LOCK==read(RUN/'live.json')['lock']
    assert (RUN/'forecast.exit').read_text().strip()=='0'
    assert all(sha(RUN/f)==h for f,h in lock['protocols'].items())
    assert sha(SRC/'score.py')==results['script']
    assert sha(CORE/'activity_router.py')==read(RUN/'live.json')['router']
    assert sha(ROOT/'configs/return-context.json')==read(RUN/'live.json')['config']
    for part in ('train','validation','test','old_dev','old_reserve','old_hold'):
        meta = read(RUN/(part+'.meta.json'))
        assert meta['base']==sha(CORE/'session_recall.py') and meta['context']==sha(CORE/'session_context.py')
        assert meta['builder']==sha(SRC/'prepare.py') and meta['x']==sha(RUN/(part+'.npz'))
        assert meta['y']==sha(RUN/(part+'.labels.json'))
        timing = read(RUN/(part+'.time.json'))
        assert timing['builder']==sha(SRC/'clock_matrix.py') and timing['engine']==sha(CORE/'return_receipts.py')
        assert timing['x']==sha(RUN/(part+'.time.npz')) and timing['inputs']==sha(RUN/(part+'.receipts.jsonl'))
    fits = [read(RUN/(k+'.fit.json')) for k in lock['settings']]
    for record in fits:
        assert record['script'] in (sha(SRC/'train.py'),sha(SRC/'feedback.py'))
    files = [p for p in RUN.iterdir() if p.is_file() and p.name!='tests.log']
    files += [PREVIOUS/'release.json',PREVIOUS/'split.json',BASE/'reserve/split.json']
    files += [ROOT/p for p in read(RUN/'split.json')['exclusion']]
    files += [PREVIOUS/'dev.history.jsonl',PREVIOUS/'hold.history.jsonl',BASE/'reserve/hold.history.jsonl']
    files += [ROOT/'configs'/k for k in ('return-context.json','session-return.json','adaptive-session.json')]
    files += [SRC/(name+'.py') for name in ('split','prepare','receipts','clock_matrix','train','feedback',
             'frontier','selection','freeze','audit','predict','score','export','live')]
    files += [CORE/(name+'.py') for name in ('session_context','session_recall','session_router','return_receipts',
             'adaptive','adaptive_session','activity_router','activity_memory','return_policy','task_journal','task_resume')]
    files += [ROOT/'scripts/session_return'/k for k in ('corpus.py','boost.py')]
    payload = dict(raw=RUN.relative_to(ROOT).as_posix(),lock=lock,lock_sha256=LOCK,
        source=read(PREVIOUS/'release.json'),split=read(RUN/'split.json'),receipts=read(RUN/'receipts.json'),
        methodology='Session metadata at strictly earlier timestamps, capped at 128 visits, 10 tasks, 30 days. '
        'Redacted text overlap up to 96 terms or missing, no generated text, titles, artifacts, state or responses. '
        'A prior completed_at timestamp is usable only if strictly earlier. Future and missing ends appear identical. '
        'Old development text rows supplement return ranking only. Open-set label means task outside the visible roster. '
        'Primary forced top-1 never executes a tool. Operational suggestions also require valid user input. '
        'Bootstrap unit is whole user-repository components for new workspaces, repositories for regression.',
        limitations=['17832 of 18336 known returns have no available wording. This is not a natural ellipsis test.',
            'An earlier finish is assumed observable immediately. API and automated events occur in this dataset.',
            'Compared with v1, both training population and features changed. Strong controls share receipt timing. '
            'Only 2 more correct answers than direct_matched out of 18336. No isolated large association gain.',
            'Previous cohorts are regression only. 5:1 wrong/ask costs are a modeling assumption. '
            'Open-set coverage is simulated from metadata. Blank text does not trigger an actual proposal.'],
        results=results['results'],models=fits,live=read(RUN/'live.json'),
        cost=dict(cpu=True,training_seconds=sum(f['seconds'] for f in fits),
             build={p.name:read(p)['seconds'] for p in files if p.parent==RUN and p.name.endswith(
                 ('.meta.json','.time.json','selection.json','frontier.json','receipts.json','split.json'))},
             scoring_seconds=results['seconds'],generation_tokens_in=0,generation_tokens_out=0,
             api_cny=0,remote_exit=0,local_checks=[read(RUN/(k+'.audit.json')) for k in lock['splits']]))
    publish('return-feedback',files,payload)


def synthetic(part):
    folder = RUN/part
    answers,elapsed = read_answers(folder)
    report = read(folder/'results.json')
    setup = read(folder/'setup.json')
    assert report['verification']==sha(folder/'scored.json')
    assert report['cost']['n']==len(answers)
    src = ['grade','worlds','reader','seal','plans']
    scripts = ['task_resume','routine','contextual_usage']
    files = [p for p in folder.iterdir() if p.is_file()]
    files += [ROOT/'data/task_resume/projects.json']
    payload = dict(raw=folder.relative_to(ROOT).as_posix(),setup=setup,lock=read(folder/'lock.json'),report=report,
        teacher='Exact generated reference plan, no model judge. Retain all first answers, no content retries.',
        gpu_seconds_in_generation_calls=elapsed,remote_exit=0)
    if part=='operator':
        assert sha(SRC/'grade.py')==report['script']
        payload.update(deterministic=read(folder/'plans.results.json'),
            caveats=['Synthetic paired worlds in 12 domains. The four original domain profiles were reused.',
                     'Current cards provide resolved defaults to all readers. Most errors arise from task choice, '
                     'failure intent or failure to clarify. Used afterwards to tune a new policy, never to validate it.',
                     'Initial deterministic replay rejected the ordering of state records. They were sorted by '
                     'timestamp before replay, preserving prompts, assignments, references and reader outputs.'])
    else:
        assert part=='binding' and sha(SRC/'transfer_score.py')==report['script']
        src.extend(['tune','transfer','transfer_score'])
        scripts.append('context_binding')
        payload.update(tuning=read(folder/'fit.json'), caveats=[
            'Paired synthetic transfer only. Different domains and three tasks. Latent routine sets the target.',
            'The intent-only output is shared by deterministic retrieval arms, state supplied by a journal.',
            'This measures operational plan recovery. It is not a real-world incidence or safety estimate.'])
    files += [SRC/(name+'.py') for name in src]
    files += [CORE/(name+'.py') for name in scripts]
    publish('return-'+part,files,payload)


if __name__=='__main__':
    assert __debug__
    for part in sys.argv[1:]:
        real() if part=='real' else synthetic(part)
