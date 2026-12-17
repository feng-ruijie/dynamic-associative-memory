"""Publish disjoint result receipts. Rechecking never changes original outputs."""
from pathlib import Path
import sys
from .fit import PREVIOUS, ROOT, EXP, RUN, DEPLOY, read, save, now, sha
from scripts.return_study.grade import read_answers

HERE = Path(__file__).parent
MODEL = ROOT/'associative_memory'
SCRIPTS = ROOT/'scripts/return_study'


def publish(label,inputs,data):
    file = EXP/('return-'+label+'-20261215.json')
    timestamp = read(file)['recorded'] if file.exists() else now()
    files = [Path(__file__),HERE/'fit.py',SCRIPTS/'paths.py',SCRIPTS/'score.py']+inputs
    artifacts = {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))}
    save(file,dict(status='complete',recorded=timestamp,raw=RUN.relative_to(ROOT).as_posix(),
                   artifacts=artifacts,**data))
    print(file.name,sha(file),len(artifacts))


def core():
    return [MODEL/(name+'.py') for name in ('task_resume','contextual_usage','context_binding',
            'local_binding','episode_change','session_recall')]


def change():
    d,c = RUN/'dose',RUN/'change'
    trial = read(c/'summary.json')
    detail = read(c/'lock.json')
    assert trial['sha256_lock']==sha(c/'lock.json') and trial['all_predictions_match']
    assert sha(d/'reanalysis-source.py')==read(d/'posthoc.json')['script']
    assert sha(d/'rows.jsonl')==read(d/'summary.json')['raw']
    assert sha(c/'decisions.gz')==read(c/'done.json')['output']
    assert sha(HERE/'changes.py')==trial['script']
    files = list(c.glob('*.*'))+list(d.glob('*.*'))+core()
    files += [HERE/(k+'.py') for k in ('infer_change','changes','draw','dose')]
    files += [RUN/'dev.outputs.json',RUN/'fit.json',DEPLOY]
    files += [PREVIOUS/k/'setup.json' for k in ('operator','binding')]
    publish('association-shift',files,dict(selection=read(RUN/'fit.json'),dose=read(d/'summary.json'),
        protocol=read(d/'lock.json'),diagnostic=read(d/'posthoc.json'),independent_protocol=detail,
        confirmation=trial,cost=dict(cpu=True,input_tokens=0,output_tokens=0,api_cny=0),
        limitations=['The fixed-dose episodes were constructed to keep identical distractors in the last '
                     'three days. All cue pairs remain balanced. At no signal, two possible outcomes are '
                     'indistinguishable. The enhanced model was designed after the original failure.',
                     'Only the independent stress sample tests the revised transient hypothesis prospectively. '
                     'It improved lapses but hurt persistent shifts, with no aggregate cost improvement.',
                     'The 6720 simulated decisions were subsequently used as development for selective ranking.']))


def confidence():
    d,s = RUN/'confidence',RUN/'stream'
    test = read(d/'summary.json')
    replay = read(s/'results.json')
    assert sha(d/'lock.json')==test['lock'] and sha(s/'lock.json')==replay['lock']
    assert test['all_choices_match'] and replay['parity']
    assert sha(HERE/'assess.py')==test['script'] and sha(HERE/'stream_score.py')==replay['script']
    assert read(d/'fit.json')['deploy']==sha(ROOT/'configs/binding-confidence.json')
    assert sha(d/'models.json')==sha(s/'models.json')
    assert sha(MODEL/'confirmation.py')==replay['calibrator']
    files = list(d.glob('*.*'))+list(s.glob('*.*'))+core()
    files += [HERE/(k+'.py') for k in ('confidence','rollout','infer_confidence','assess','longitudinal',
              'infer_stream','stream_score','demo','draw')]
    files += [MODEL/(k+'.py') for k in ('binding_confidence','confirmation','context_planner','return_policy')]
    files += [ROOT/'configs/binding-confidence.json',RUN/'change/lock.json',RUN/'change/events.gz',RUN/'change/labels.json']
    publish('context-confidence',files,dict(fit=read(d/'fit.json'),protocol=read(d/'lock.json'),
        single=test,stream_protocol=read(s/'lock.json'),longitudinal=replay,
        cost=dict(cpu=True,api_cny=0,input_tokens=0,output_tokens=0,
                  local_parity=[read(p/'local.json') for p in (d,s)]),
        interpretation=['Independent synthetic generators, unbalanced observations, no text generation. '
             'There is always a sampled future choice. Ask costs 1 and wrong costs 5 by assumption.',
             'The confidence model was selected on a separate 6720-row study. Comparison of context vs '
             'complete was specified after the first 14400 new choices, before 800 forward streams.',
             'Breakdowns and selective accuracy must be read with coverage. No autonomous execution.']))


def reader(name):
    folder = RUN/name
    read_answers(folder)
    result = read(folder/'results.json')
    setup = read(folder/'setup.json')
    assert sha(folder/'scored.json')==result['verification']
    assert sha(HERE/('grade.py' if name=='operator' else 'path_score.py'))==result['script']
    assert result['cost']['n']==setup['calls']
    files = list(folder.glob('*.*'))+core()
    files += [HERE/'build.py',SCRIPTS/'grade.py',SCRIPTS/'reader.py',SCRIPTS/'seal.py',
              RUN/'fit.json',DEPLOY,MODEL/'memory_bundle.py']
    if name=='path':
        files += [HERE/'paths.py',HERE/'path_score.py',MODEL/'memory_path.py']
        tag = 'three-hop'
        caveats = ['Only the script can be reached directly. Directed typed edges and catalog validity are '
                   'supplied. Tasks are synthetic. Forced path selection permits ties, including binary-edge ties.',
                   'Latent reference order changes by swapping the intermediate relation. Candidate use times '
                   'and individual use counts match exactly across paired worlds.']
    else:
        files.append(HERE/'grade.py')
        tag = 'memory-bundle'
        caveats = ['The initial builder stopped on an ID collision between roles before sealing or inference. '
                   'Role-namespaced identities were used for every final example and arm. No scored output edited.',
                   'Synthetic paired interactions. Forced full retrieval is separate from committed suggestions. '
                   'Gold plan and catalog values are independent of method. Reader receives three selected cards, '
                   'so this is a structured argument recovery task, not open-ended agent behavior.']
    publish(tag,files,dict(protocol=setup,lock=read(folder/'lock.json'),report=result,limitations=caveats))


if __name__=='__main__':
    assert __debug__
    for part in sys.argv[1:]:
        if part=='change':
            change()
        elif part=='confidence':
            confidence()
        elif part in ('operator','path'):
            reader(part)
        else:
            raise ValueError(part)
