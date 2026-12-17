"""Seal delivery-channel tests separately from naturally observed session results."""
from pathlib import Path
import json
from associative_memory import trusted_activity as live, receipt_trust as trust
from .sample import RUN, ROOT, OLD, PREVIOUS, read, sha, now, save
from .evidence import LOCKS, load
from .score import FROZEN
from scripts.return_study.paths import EXP

REPORT = EXP/'return-availability-20261215.json'


def archive():
    score = read(RUN/'results.json')
    assert score['script']==sha(Path(__file__).with_name('score.py')) and score['output']==sha(RUN/'decisions.npz')
    assert score['lock']==FROZEN==sha(RUN/'gates.lock.json')
    lock = read(RUN/'gates.lock.json')
    assert lock['engine']==sha(Path(trust.__file__)) and lock['models']==sha(RUN/'gates.json')
    assert sha(live.CONFIG)==live.DIGEST
    assert read(live.CONFIG)['policy']==read(RUN/'gates.json')['online']
    assert read(RUN/'parity.json')['engine']==sha(Path(live.__file__))
    aux = [live.CONFIG,ROOT/'configs/return-context.json',Path(__file__).with_name('predict.py'),
           ROOT/'associative_memory/return_policy.py']
    for part in LOCKS:
        load(part)
        check = read(RUN/(part+'.lock.json'))
        assert all(check['files'][q.name]==sha(q) for q in aux[1:])
        assert read(RUN/(part+'.design.json'))['design']==sha(Path(__file__).with_name('design.py'))
    files = list(RUN.glob('*.*'))+list(Path(__file__).parent.glob('*.py'))+aux
    files.extend(ROOT/'associative_memory'/(k+'.py') for k in
        ('session_recall','session_context','return_receipts','receipt_trust','trusted_activity','activity_memory'))
    files.extend(OLD/(p+'.jsonl') for p in ('train','validation','test','validation.receipts'))
    files.extend([PREVIOUS/'release.json',OLD/'context.lock.json',ROOT/'scripts/return_study/score.py'])
    artifacts = {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))}
    obj = dict(status='complete',recorded=read(REPORT)['recorded'] if REPORT.exists() else now(),
        raw=RUN.relative_to(ROOT).as_posix(),source=read(PREVIOUS/'release.json'),cohort=read(RUN/'field.json'),
        lock=lock,models=read(RUN/'gates.json'),result=score,live=read(RUN/'parity.json'),artifacts=artifacts,
        cost=dict(model_calls=0,input_tokens=0,output_tokens=0,api_cny=0,device='CPU',
            design={p:read(RUN/(p+'.design.json'))['seconds'] for p in LOCKS},
            remote={p:read(RUN/(p+'.complete.json')) for p in LOCKS}),
        conditions=dict(native='Completion visible when observed.', lag15='Add 15 minutes to receipt time.',
            batch='Poll every 30 minutes within the workspace, see all earlier arrivals at next poll.',
            lost70='Independently drop 70% of receipts using a fixed seed.',failure='Stop after 12 entries.',
            offline='No acknowledgements arrive.'),
        interpretation=['Six simulations of the same real requests. The mean weights regimes equally. '
                        'A deployment with different reliability can have different results.',
                        'No actor, repo or workspace shared with training. Some users or repos separately overlap '
                        'earlier evaluation, always with different workspace pairs.',
                        'Native is best served by the timely-acknowledgement model. Feedback provides only '
                        'a small additional gain over availability features. Acknowledgement delay is simulated.',
                        'Outcomes update the history after each timestamp. No current decision teaches itself. '
                        'Open-set ask cost 1, wrong cost 5. Actual blank inputs do not generate direct actions.'])
    save(REPORT,obj)
    print(REPORT.name,sha(REPORT),len(artifacts))


if __name__=='__main__':
    assert __debug__
    archive()
