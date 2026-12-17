"""Archive the raw BF16 first outputs, selection decisions, budget and failure modes."""
from collections import Counter
from pathlib import Path
import sys
from .io import ROOT,RUN,sha,read,save,now
from scripts.return_study.paths import EXP
from scripts.return_study.grade import read_answers

SRC=Path(__file__).parent
CORE=ROOT/'associative_memory'
SCRIPTS=ROOT/'scripts/return_study'


def emit(tag,parts,files,summary):
    files=list(files)+[Path(__file__),SRC/'io.py',SCRIPTS/'reader.py',SCRIPTS/'seal.py',SCRIPTS/'grade.py']
    costs={}
    for p in parts:
        folder=RUN/p
        answers,seconds=read_answers(folder)
        files.extend(f for f in folder.rglob('*') if f.is_file())
        info=read(folder/'setup.json')
        report=read(folder/'report.json')
        lock=read(folder/'lock.json')
        log=(folder/'read.log').read_text(encoding='utf8')
        assert 'FINISHED' in log and 'max_new_tokens' in lock and not lock['truncation']
        assert len(answers)==info['calls']==report['cost']['n']
        assert sum(r['finish']=='length' for r in answers.values())==report['cost']['caps']
        costs[p]=dict(raw=folder.relative_to(ROOT).as_posix(),model=report.get('environment',report.get('model')),
                        setup=info,lock=lock,receipt=report['cost'],generation_seconds=seconds,
                        max_input=max(r['input_tokens'] for r in answers.values()),
                        max_output=max(r['output_tokens'] for r in answers.values()),
                        oom_splits=log.count('OOM without output'),first_only=True)
    dest=EXP/('scope-'+tag+'-20261215.json')
    save(dest,dict(status='complete',recorded=read(dest)['recorded'] if dest.exists() else now(),
       stages=costs,results=summary,artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))}))
    print(dest.name,sha(dest))


def lifetime():
    details={}
    for k in ['dev','hold']:
        d=RUN/k
        result=read(d/'report.json')
        assert result['scorer']==sha(CORE/'scope_memory.py') and result['script']==sha(SRC/'score.py')
        assert result['outputs']==sha(d/'forecast.json')
        rows=read(d/'forecast.json')
        # Missing or invalid evidence can appropriately trigger an operational
        # question, but report stricter scores as well.
        sensitivity={}
        for subset in ('all','zh','mixed'):
            cases=read(d/'labels.json')
            kept=[r for r,y in zip(rows,cases,strict=True) if subset=='all' or y.get('language')==subset]
            if not kept:
                continue
            correct=[r for r in kept if r['truth']==r['methods']['scope']['target']]
            sensitivity[subset]=dict(n=len(kept),operational=len(correct),excluding_invalid_credit=sum(
                  r['methods']['scope']['reason']!='invalid' for r in correct),
                  invalid_barriers=sum(r['methods']['scope']['reason']=='invalid' for r in kept))
        details[k]=dict(report=result,diagnostic=sensitivity)
    details['notice']='Synthetic scope wording. The rule covered all narrow development templates. '
    details['notice']+='New wording tested separately. Writer uses one model call per edit, direct readers one per query. '
    details['notice']+='An initial development aggregation error passed a dictionary to asdict; corrected before '
    details['notice']+='the first score, no prompt, raw output or label changes.'
    emit('lifetime',['dev','hold'],[CORE/'scope_memory.py',SRC/'score.py',SRC/'dev.py',SRC/'hold.py'],details)


def replay():
    result=read(RUN/'replay/report.json')
    assert result['code']==sha(SRC/'replay_score.py') and result['verification']==sha(RUN/'replay/scored.json')
    emit('replay',['replay'],[SRC/'replay.py',SRC/'replay_score.py',CORE/'scope_memory.py',CORE/'directive_ledger.py'],
         dict(report=result,caution='Repeated probes on one frozen snapshot, not four independent histories. '
           'A compact array prompt often returned a single number. Invalid writes remain explicit, not replaced.'))


def workspace():
    result=read(RUN/'workspace/report.json')
    assert result['code']==sha(SRC/'workspace_score.py') and result['output']==sha(RUN/'workspace/scored.json')
    emit('workspace',['workspace'],[SRC/'workspace.py',SRC/'workspace_score.py',SRC/'replay_score.py',
         CORE/'scope_memory.py',CORE/'directive_ledger.py',CORE/'scoped_planner.py',CORE/'task_resume.py',
         CORE/'task_journal.py'],result)


def feedback():
    result=read(RUN/'feedback/report.json')
    assert result['script']==sha(SRC/'feedback_score.py') and result['scores']==sha(RUN/'feedback/scored.json')
    emit('feedback',['feedback'],[SRC/'feedback.py',SRC/'feedback_score.py',
         CORE/'conditional_usage.py',SCRIPTS/'score.py'],result)


if __name__=='__main__':
    assert __debug__
    for name in sys.argv[1:]:
        {'lifetime':lifetime,'replay':replay,'workspace':workspace,'feedback':feedback}[name]()
