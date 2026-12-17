"""Check recorded inputs, runtime parity and outputs, then publish a compact receipt."""
import json
from pathlib import Path

import numpy as np

from associative_memory import adaptive as a, adaptive_session as live, session_recall as sr
from scripts.session_return import corpus as c
from .paths import RUN, PRIOR, CONFIG, REPORT, STAGE, ROOT, sha, save, read, now
from .score import FROZEN


def archive():
    lock = read(RUN/'locked.json')
    assert sha(RUN/'locked.json') == FROZEN
    assert sha(CONFIG) == live.DIGEST == read(RUN/'fit.json')['deployment']
    assert sha(RUN/'reserve.remote.log') == '8f1b64e0e4e30fcab17a68b424cc1044940ba18aba3a39aff74910c820edd4a2'
    assert sha(RUN/'reserve.remote.json') == 'a5f47e5181883e9d6dce0bdbbbed8539631551ca9793f8ab18effcd4802fcd73'
    assert read(RUN/'reserve.remote.json') == read(RUN/'reserve.remote.log')
    assert read(RUN/'remote.json') == json.loads((RUN/'remote.log').read_text().splitlines()[1])
    assert read(RUN/'parity.json')['router'] == sha(Path(live.__file__))
    assert read(RUN/'parity.json')['requests'] == 5511
    assert read(RUN/'scores.json')['lock'] == FROZEN
    src = Path(__file__).parent
    assert sha(src/'score.py') == read(RUN/'scores.json')['script']
    assert sha(src/'reserve.py') == read(STAGE/'split.json')['script']
    assert sha(Path(sr.__file__)) == read(STAGE/'hold.features.json')['model']
    for name in ('fit', 'experts', 'parity'):
        assert sha(src/(name+'.py')) == read(RUN/(name+'.json'))['script']
    remote = {}
    for part, prefix in [('regression', ''), ('reserve', 'reserve.')]:
        receipt = read(RUN/(prefix+'remote.json'))
        local = read(RUN/(part+'.receipt.json'))
        assert receipt['lock'] == FROZEN and receipt['remote'] and not local['remote']
        assert all(receipt[k] == local[k] for k in ('rows','methods','predictions','weights','votes','lock'))
        remote[part] = receipt
    assert 'Ran 179 tests' in (RUN/'test.log').read_text(encoding='utf8')
    assert (RUN/'test.log').read_text(encoding='utf8').strip().endswith('OK')
    assert read(PRIOR/'release.json')['sha'] == c.REV
    for k, p in {'heads.json': PRIOR/'heads.json', 'adaptive.py': Path(a.__file__),
                 'predict.py': src/'predict.py', 'policy.json': RUN/'policy.json',
                 'return.json': RUN/'return.json'}.items():
        assert sha(p) == lock['hashes'][k]
    files = [p for p in RUN.rglob('*') if p.is_file()]
    files.extend(src.glob('*.py'))
    files.extend([CONFIG, live.POLICY, Path(a.__file__), Path(live.__file__), Path(sr.__file__),
                  ROOT/'associative_memory/session_router.py', ROOT/'tests/test_adaptive_session.py'])
    files.extend(PRIOR/k for k in (
        'release.json','split.json','heads.json','boost.json','locked.json','verified.json','predictions.npy',
        'dev.history.jsonl','dev.features.json','dev.design.npz','dev.evaluation.json',
        'hold.design.npz','hold.evaluation.json','hold.features.json'))
    files.extend(Path(c.__file__).with_name(k+'.py') for k in
                 ('corpus','features','boost','nonlinear','report'))
    fixed = a.weights(np.zeros((1,len(a.SIGNALS))), read(RUN/'policy.json')['fixed'])[0]
    score = read(RUN/'scores.json')
    report = dict(status='complete', recorded=read(REPORT)['recorded'] if REPORT.exists() else now(),
        source=read(PRIOR/'release.json'), original_policy=c.POLICY,
        raw=RUN.relative_to(ROOT).as_posix(), lock=lock, lock_sha256=FROZEN,
        sampling='Previously excluded bucket-0 workspaces, dropping repositories used in development. '
                 'No development user or repo overlap. 241 of 458 reserve actors also appear in the '
                 'prior evaluation in other repositories. No shared task state. No deduplication.',
        development=dict(experts=read(RUN/'experts.json'), gate=read(RUN/'fit.json'),
            order=a.EXPERTS, constant_weights=fixed.tolist(), signals=a.SIGNALS,
            description='Softmax gate on prefix and request. Latest, exp(10*best lexical similarity), '
                        'frequency, prior dynamic, and an older-only tree fit on development switch events '
                        'with at least two older candidates. Every expert runs regardless of target. '
                        'Gate learned by regularized mixture log loss on grouped out-of-fold estimates.'),
        scoring='True task at top 1 among 2-10 previously seen tasks, before appending the observed visit. '
                'All eligible requests forced to choose. Gain/wins/losses relative to each control with '
                'positive values favoring adaptive. Correct task gap and switch used only to report slices. '
                'No semantic judge, LLM generation, tool execution, parameter recovery or new-task rejection.',
        results=score['result'], data_build=dict(extraction=read(STAGE/'split.json'),
            prefix_features_and_shuffle=read(STAGE/'hold.features.json'),
            reuse='Old dev and regression feature archives reused. No LLM writes or embedding index.'),
        cost=dict(compute='CPU', api_cny=0, llm_calls=0, input_tokens=0, output_tokens=0,
                  remote=remote, remote_folder=RUN.relative_to(ROOT).as_posix(),
                  remote_exit_codes=dict(regression=0, reserve=0),
                  local=[read(RUN/(p+'.receipt.json')) for p in ('reserve','regression')],
                  parity=read(RUN/'parity.json'), scoring=score['timing'],
                  deployment_bytes_additional=CONFIG.stat().st_size),
        checks='Exact local and remote choices, float32 weights and votes. All 5511 reserve history replays '
               'agree with production router. Regression controls match prior. 179 tests passed.',
        limitations=['Only known tasks are eligible. Inputs mask identifiers and cap normalized terms at 96. '
                     'The direct text expert uses token overlap. No dense semantic embeddings.',
                     'Stay accuracy falls. Short and week slices do not establish an advantage. '
                     '28 of the 32 net gains are on API events. Old last-per-workspace accuracy fell.',
                     'First journal isolation test had no registered tasks for its second owner and reached '
                     'the explicit fallback. After registering two tasks for that owner the no-history '
                     'assertion passed. No changes to evaluated models or test cases.'],
        artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)})
    # Normalize tuple fields to the JSON representation for idempotent verification.
    save(REPORT, json.loads(json.dumps(report, allow_nan=False)))
    print(REPORT.name, sha(REPORT), len(files))


if __name__ == '__main__':
    assert __debug__
    archive()
