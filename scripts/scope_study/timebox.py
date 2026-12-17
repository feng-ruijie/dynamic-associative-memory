"""Seal the two-hour run. Score only comparisons with the entire planned question set."""
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter
import json
from .io import RUN,ROOT,read,sha,save,now
from .workspace_score import sp,updates,prepare_query,intent,clean
from .checkpoint import DEST as SNAP
from .closeout import KNOWN,COLD,EXP,persist
from scripts.return_study.grade import read_answers
from associative_memory.task_journal import TaskJournal

W=RUN/'workspace'


def main():
    begin=perf_counter()
    progress=read(W/'budget.json')
    assert (W/'raw.jsonl').read_bytes().startswith((SNAP/'sample.jsonl').read_bytes())
    links=read(W/'evidence.json')
    lookup={(e['key'],e['method']):e['job'] for e in links}
    methods={e['job']:e['method'] for e in links}
    raw={}
    caps=Counter()
    durations=0.
    for line in (W/'raw.jsonl').read_text(encoding='utf8').splitlines():
        batch=json.loads(line)
        assert batch['lock']==sha(W/'lock.json')
        durations+=batch['seconds']
        for row in batch['rows']:
            assert row['key'] not in raw and row['key'] in methods
            raw[row['key']]=row
            if row['finish']=='length':
                caps[methods[row['key']]]+=1
    assert len(raw)==progress['completed']
    complete=Counter(methods[k] for k in raw)
    partial={k:v-complete[k] for k,v in Counter(methods.values()).items() if v>complete[k]}
    assert all(k not in partial for k in ('intent0','intent1','read0','read1','typed_compact','old_format'))
    save(W/'pending.json',dict(not_returned=[e['job'] for e in links if e['job'] not in raw],
         count=partial,lock=sha(W/'lock.json')))
    expected={(e['id'],e['probe']):e['results']['typed_compact'] for e in read(SNAP/'primary.json')}
    verified=0
    for item in read(W/'input.json'):
        k=item['id']
        reply=raw[lookup[k,'typed_compact']]
        op=sp.decode_fields(reply['output'] if reply['finish']=='eos' else '')
        with TaskJournal(':memory:',k) as db:
            db.record_batch(item['events'])
            planner=sp.ScopedPlanner(db)
            for src,day,view,task,effect in updates(item,op):
                planner.record(item['queries'][0]['project'],source=src,when=day,view=view,target=task,effect=effect)
            for i,query in enumerate(item['queries']):
                q=prepare_query(query,intent(raw[lookup[k,'intent'+str(i)]]))
                n=db.db.total_changes
                assert clean(planner.suggest(q).plan)==expected[k,i]
                assert db.db.total_changes==n
                verified+=1
    prior=read(EXP/'scope-workspace-snapshot-20261215.json')
    files=[p for p in W.iterdir() if p.is_file()]+[p for p in SNAP.iterdir() if p.is_file()]
    files.extend([Path(__file__),Path(__file__).with_name('workspace_score.py'),
            Path(__file__).with_name('workspace.py'),ROOT/'associative_memory/scoped_planner.py',
            ROOT/'associative_memory/task_journal.py',ROOT/'associative_memory/task_resume.py',
            ROOT/'scripts/return_study/reader.py',EXP/'scope-workspace-snapshot-20261215.json'])
    if not (EXP/'scope-window-20261215.json').exists():
        path=EXP/'scope-window-20261215.json'
        save(path,dict(status='Primary complete; secondary arms timeboxed and unscored',recorded=now(),
              cutoff=progress,completed_by_arm=complete,pending_by_arm=partial,caps_by_arm=caps,
              raw=W.relative_to(ROOT).as_posix(),primary=prior['answers'],paired=prior['paired'],
              sql_checks=verified,model=read(W/'environment-0.json'),budget=read(W/'lock.json'),
              generation_seconds=durations,verification_seconds=perf_counter()-begin,
              input_tokens=sum(e['input_tokens'] for e in raw.values()),
              output_tokens=sum(e['output_tokens'] for e in raw.values()),
              reason='Repeated output loops in supplementary comparisons. Stopped our foreground inference '
              'at a durable batch boundary to respect the two-hour window. No returned answer regenerated. '
              'Current locked order, not correctness, determines missing jobs. No scores on partial arms.',
              artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in files}))
    path=EXP/'scope-window-20261215.json'
    print(path.name,sha(path),complete,partial,caps)
    total(W,read(path))


def total(root,workspace):
    files=[Path(__file__),EXP/'scope-window-20261215.json',RUN/'tests.log',
        ROOT/'scripts/companion_study/figure.py',EXP/'companion-strength-20261215.png',
        ROOT/'runs/companion-figures-20261215/repositories.json']
    data={}
    for name,part in dict(dev=RUN/'dev',hold=RUN/'hold',replay=RUN/'replay',
            known=KNOWN/'reader',cold=COLD/'reader',feedback=RUN/'feedback').items():
        jobs,elapsed=read_answers(part)
        rec=read(part/'finished.json')
        data[name]=dict(calls=len(jobs),input_tokens=rec['input_tokens'],output_tokens=rec['output_tokens'],
                        caps=rec['caps'],generation_seconds=elapsed,seconds=rec['seconds'],
                        raw=part.relative_to(ROOT).as_posix())
        files.extend(part/k for k in ('finished.json','raw.jsonl','lock.json','environment-0.json','read.log'))
    data['workspace']=dict(calls=workspace['cutoff']['completed'],input_tokens=workspace['input_tokens'],
              output_tokens=workspace['output_tokens'],caps=sum(workspace['caps_by_arm'].values()),
              generation_seconds=workspace['generation_seconds'],raw=workspace['raw'])
    totals={k:sum(row[k] for row in data.values()) for k in ('calls','input_tokens','output_tokens','caps','generation_seconds')}
    totals['tokens']=totals['input_tokens']+totals['output_tokens']
    assert 'Ran 227 tests' in (RUN/'tests.log').read_text(encoding='utf8')
    files.extend(ROOT/'tests'/name for name in ('test_association_scope.py','test_trial_planner.py',
                                               'test_companion_recall.py','test_transition_filter.py'))
    persist('scope-costs',files,stages=data,observed=totals,tests=227,api_cny=0,
         note='Counts completed BF16 outputs only. No padding in input counts, first terminal ID included. '
          'Each answer once. No regeneration. Follow-up and workspace partly concurrent. Timings are not additive '
          'wall clock or billable hours. Rental fees not available. No API calls. Conditional launcher checks '
          'read.log; feedback started independently before the final control finished and did not duplicate.')
    print(totals)


if __name__=='__main__':
    assert __debug__
    main()
