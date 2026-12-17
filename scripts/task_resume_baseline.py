"""Post-hoc non-learning baseline. Index the set of tasks ever used per view."""
from datetime import datetime
from time import perf_counter
from pathlib import Path
from collections import Counter
from associative_memory.task_resume import plan
from .task_resume_dev import ROOT,DATA,RUN,EXP,save,read,digest


def resolve(events,request):
    # If more than one task used this view, abstain unless an explicit pin overrides it.
    seen={e['task'] for e in events if e['time']<request['time'] and e['project']==request['project']
          and e['kind']=='run' and e['status']=='ok' and e.get('accepted') and not e.get('once')
          and request.get('active_view') and e.get('view')==request['active_view']}
    return plan(events,request,policy='last_in_view' if len(seen)==1 else 'ask')[0]


def main():
    start=perf_counter()
    cases=read(DATA/'events.json')
    predictions=[dict(id=c['case_id'],plan=resolve(c['events'],c['request'])) for c in cases]
    file=RUN/'unique-view-baseline.json'
    save(file,predictions)
    expected=read(DATA/'expected.json')
    dynamic={x['case_id']:x['proposal'] for x in read(RUN/'scored.json')['association']}
    report=dict(status='Additional baseline chosen after inspecting the development results. Not an independent test.',
                recorded=datetime.now().astimezone().isoformat(),n=len(cases),
                exact=sum(r['plan']==expected[r['id']]['expected'] for r in predictions),
                differs_from_association=sum(r['plan']!=dynamic[r['id']] for r in predictions),
                rule='Last reusable task in view only when unambiguous; otherwise ask, preserving explicit directives.',
                input_tokens=0,output_tokens=0,model_calls=0,build_calls=0,api_cny=0,seconds=perf_counter()-start,
                artifacts={file.relative_to(ROOT).as_posix():digest(file)},source=digest(Path(__file__)),
                primary=digest(EXP))
    dest=EXP.with_name('task-resume-view-baseline-20261214.json')
    if dest.exists():
        for field in ('seconds','recorded'):
            report[field]=read(dest)[field]
    save(dest,report)
    print(report['n'],report['exact'],report['differs_from_association'],digest(dest))


if __name__=='__main__':
    main()
