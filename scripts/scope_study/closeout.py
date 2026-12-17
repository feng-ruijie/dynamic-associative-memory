"""High-level receipts for follow-ups, failures, and total measured usage."""
from pathlib import Path
from collections import Counter
from time import perf_counter
import json,sys,re
from .io import ROOT,RUN,now,read,save,sha
from scripts.return_study.paths import EXP
from scripts.return_study.grade import read_answers

SRC=Path(__file__).parent
CORE=ROOT/'associative_memory'
COLD=ROOT/'runs/companion-discovery-20261215'
KNOWN=ROOT/'runs/companion-history-20261215'
EXTRA=ROOT/'runs/companion-novelty-20261215'
STRESS=ROOT/'runs/companion-robustness-20261215'
SUBJECTS=ROOT/'runs/companion-live-20261215'


def persist(label,files,**data):
    dest=EXP/(label+'-20261215.json')
    files=list(files)+[Path(__file__),SRC/'io.py']
    save(dest,dict(status='complete',recorded=read(dest)['recorded'] if dest.exists() else now(),
         **data,artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))}))
    print(dest.name,sha(dest),flush=True)


def retention():
    noise=RUN/'noise'
    trial=RUN/'replicate'
    follow=RUN/'feedback'
    for folder in (noise,trial):
        assert (folder/'run.exit').read_text().strip()=='0'
        assert sha(folder/'results.gz')==read(folder/'done.json')['output']
        assert sha(folder/'labels.json')==read(folder/'lock.json')['labels']
        assert read(folder/'done.json')['lock']==sha(folder/'lock.json')
    assert read(trial/'summary.json')['all_local_decisions_match']
    assert read(trial/'summary.json')['policy']==sha(trial/'policy.json')
    assert read(noise/'summary.json')['matches']
    assert sha(follow/'sqlite.json')==read(follow/'live.json')['output']
    files=list(noise.glob('*.*'))+list(trial.glob('*.*'))+list(follow.glob('*.*'))
    files.extend(SRC/(k+'.py') for k in ('noise','noise_run','noise_score','replicate','replicate_score',
                                          'feedback_live','feedback_score','postcontrols','feedback'))
    files.extend(CORE/(k+'.py') for k in ('retention','trial_planner','transition_filter','conditional_usage',
                                           'scoped_planner','scope_memory','task_journal'))
    persist('scope-retention',files,prior=dict(controls=read(follow/'post.report.json'),
          deployment=read(follow/'live.json'),raw=follow.relative_to(ROOT).as_posix()),
          challenge=dict(raw=noise.relative_to(ROOT).as_posix(),protocol=read(noise/'lock.json'),
                         summary=read(noise/'summary.json')),
          replication=dict(raw=trial.relative_to(ROOT).as_posix(),protocol=read(trial/'lock.json'),
                           frozen=read(trial/'policy.json'),summary=read(trial/'summary.json')),
          caution=['The first 3000 noisy profiles serve as calibration for the 6000-profile replication. '
             'Their random draws are disjoint but not different generators. Both receive typed trial dates.',
             'An initial assert predicted the chosen threshold incorrectly. Removed that assumption before '
             'any new seeds were generated. The stated development rule chose .57 and was sealed before evaluation.',
             'Confidence .57 is a coverage experiment, not the threshold for 5:1 losses. Only adopt on actual '
             'independent user actions. A forced or predicted action must not train its own association.'])


def robustness():
    report=read(STRESS/'report.json')
    assert sha(COLD/'results.json')==report['source']
    assert report['script']==sha(ROOT/'scripts/companion_study/stress.py')
    folders=(KNOWN,EXTRA,COLD)
    sources={k.name:dict(n=len(list((k/'source').glob('*.json'))),
              commits=sum(read(z)['n'] for z in (k/'source').glob('*.json'))) for k in folders}
    files=[STRESS/'report.json',ROOT/'scripts/companion_study/stress.py',COLD/'results.json',
           COLD/'unseen.cold.gz',COLD/'predicted.npz',CORE/'companion_memory.py']
    persist('companion-robustness',files,raw=STRESS.relative_to(ROOT).as_posix(),
        metrics=report,sources=sources,live={p.stem:read(p) for p in SUBJECTS.glob('*.json')},
        limits='Additional slices of already measured co-editing. File suffix proxies include tests and '
               'notebooks. Use the original cohort for overall conclusions. Git object packs are cached '
               'outside the raw result directory. Analysis uses no external inference.')


def total():
    t=perf_counter()
    folders=dict(dev=RUN/'dev',hold=RUN/'hold',replay=RUN/'replay',known=KNOWN/'reader',cold=COLD/'reader',
                 workspace=RUN/'workspace',feedback=RUN/'feedback')
    entries={}
    files=[ROOT/'scripts/return_study/reader.py',ROOT/'scripts/return_study/grade.py',RUN/'tests.log']
    for name,folder in folders.items():
        answers,seconds=read_answers(folder)
        groups=[json.loads(line) for line in (folder/'raw.jsonl').read_text(encoding='utf8').splitlines()]
        config=read(folder/'lock.json')
        spec=read(folder/'setup.json')
        finish=read(folder/'finished.json')
        env=read(folder/'environment-0.json')
        tags={e['job']:e['method'] for e in read(folder/'evidence.json')}
        caps=Counter(tags[k] for k,v in answers.items() if v['finish']=='length')
        assert finish['caps']==sum(caps.values()) and finish['n']==len(answers)
        assert env['dtype']=='torch.bfloat16' and not config['truncation']
        details=dict(raw=folder.relative_to(ROOT).as_posix(),model=env['model'],dtype=env['dtype'],
             accelerator=env['accelerator'],limit=config['max_new_tokens'],context=config['context'],
             questions=spec['questions'],calls=len(answers),batches=len(groups),
             input_tokens=finish['input_tokens'],output_tokens=finish['output_tokens'],
             padded_input=sum(len(g['rows'])*g['width'] for g in groups),max_input=max(v['input_tokens'] for v in answers.values()),
             max_output=max(v['output_tokens'] for v in answers.values()),caps=finish['caps'],cap_arms=caps,
             reserve=finish['api_cny'],runtime_seconds=finish['seconds'],generation_seconds=seconds,
             build_seconds=spec['seconds'],first_only=True,
             oom=(folder/'read.log').read_text(encoding='utf8').count('OOM without output'))
        entries[name]=details
        files.extend(folder/k for k in ('environment-0.json','lock.json','finished.json','raw.jsonl',
                       'read.exit','read.log','setup.json','report.json'))
    totals={metric:sum(e[metric] for e in entries.values()) for metric in ('calls','batches','input_tokens',
                 'output_tokens','padded_input','caps','runtime_seconds','generation_seconds','oom','build_seconds')}
    totals['model_tokens']=totals['input_tokens']+totals['output_tokens']
    totals['api_cny']=sum(e['reserve'] for e in entries.values())
    tests=(RUN/'tests.log').read_text(encoding='utf8')
    assert tests.strip().endswith('OK')
    count=int(re.search(r'Ran (\d+) tests',tests)[1])
    files.extend(ROOT/'tests'/(k+'.py') for k in ('test_association_scope','test_trial_planner','test_transition_filter','test_companion_recall'))
    persist('scope-costs',files,workloads=entries,total=totals,tests=count,
       note='Seven BF16 readers on one remote accelerator. Workspace and feedback overlap. Sums of job runtimes '
            'are not wall-clock duration. Input counts exclude padding. Token output includes the stop ID. '
            'No regeneration of returned answers. Prompt decomposition and code-only controls share model calls. '
            'Public-history fitting, scoring, and CPU checks are recorded in separate reports. No API fees. '
            'Machine time, storage and network billing unavailable.',
       scheduling='The feedback run was manually started once after verifying there were no prior outputs. '
            'The older conditional queue checks for the existing read log before launch, preventing duplicate work.')
    print(totals,count)


if __name__=='__main__':
    assert __debug__
    for entry in sys.argv[1:]:
        {'retention':retention,'robustness':robustness,'total':total}[entry]()
