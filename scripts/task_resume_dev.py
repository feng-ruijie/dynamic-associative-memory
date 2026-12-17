"""Generate and score counterfactual agent-resumption development fixtures.

Only the scorer receives the expected actions. No actual tools are invoked.
"""
from copy import deepcopy
from collections import Counter,defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json, sys

from associative_memory.task_resume import plan

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/task_resume'
RUN=ROOT/'runs/task-resume-dev-20261214'
EXP=ROOT/'benchmarks/reproduction/experiments/task-resume-dev-20261214.json'
METHODS=('ask','last','frequency','last_in_view','permuted','association')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path,obj):
    payload=json.dumps(obj,ensure_ascii=False,indent=2)+'\n'
    if path.exists():
        assert json.loads(payload)==read(path),path
        return
    with path.open('x',encoding='utf8',newline='\n') as f:
        f.write(payload)


def generate():
    inputs=[]
    labels={}
    for p in read(DATA/'projects.json'):
        project=p['project']
        tasks=p['tasks']
        views=p['views']
        for chosen in (0,1):
            tid,title,tool,base,permanent,fix,problem,one_time=tasks[chosen]
            other=tasks[1-chosen][0]
            history=[]

            def add(kind,target,message,**values):
                i=len(history)
                history.append(dict(id=f'm{i}',time=i+1,project=project,task=target,kind=kind,
                                    text=message,**values))

            def run(target,view,status='ok',**params):
                i=len(history)
                add('run',target,'运行回执',run_id=f'job-{i}',view=view,
                    status=status,accepted=status=='ok',**params)
                return history[-1]['run_id']

            def record(category,answer,*,view=None,phrase='再帮我跑一轮。',intent='repeat',**fields):
                # Identifiers are opaque to the planner. The requested action is
                # deliberately indeterminate in some cases.
                key=sha256(f'{project}/{chosen}/{category}'.encode()).hexdigest()[:14]
                prompt=dict(text=phrase,project=project,time=len(history)+8,intent=intent,active_view=view,**fields)
                inputs.append(dict(case_id=key,events=deepcopy(history),request=prompt))
                labels[key]=dict(category=category,expected=deepcopy(answer),world=chosen,project=project)

            def expected(idx):
                ident,_,op,cfg,*_=tasks[idx]
                return dict(action='propose',task=ident,tool=op,arguments=deepcopy(cfg),output='fresh')

            for name,subject,op,cfg,*_ in tasks:
                add('register',name,'帮我'+subject,tool=op,config=cfg)
            ask=dict(action='clarify',options=sorted(t[0] for t in tasks))
            # Same task order, frequencies, user wording and active view in the two
            # worlds. Only which workspace artifact was used with which task varies.
            for phase in range(3):
                for idx in (0,1):
                    run(tasks[idx][0],views[int(idx!=chosen)])
            record('paired_history',expected(chosen),view=views[0])
            record('change_view',expected(1-chosen),view=views[1])
            record('no_cue',ask)
            # Exactly balanced usage under the same artifact must not force a guess.
            saved=deepcopy(history)
            history=history[:2]
            run(tid,views[0])
            run(other,views[0])
            record('tie',ask,view=views[0])
            history=deepcopy(saved)
            # Interleaved unrelated task in a different workspace.
            run(other,views[0])
            history[-1]['project']='其他项目'
            record('scope',expected(chosen),view=views[0])
            history=deepcopy(saved)
            run(other,views[0],once=True)
            record('temporary_distraction',expected(chosen),view=views[0])
            history=deepcopy(saved)
            # An explicit instruction outranks repeated co-use.
            add('pin_next',other,'下次先继续另一项任务。')
            record('explicit_priority',expected(1-chosen),view=views[0])
            history=deepcopy(saved)
            add('set_default',tid,'这个任务以后都按新配置运行。',patch=permanent)
            changed=expected(chosen)
            changed['arguments'].update(permanent)
            run(tid,views[0],once=True,override=one_time)
            record('persistent_vs_once',changed,view=views[0])
            failed=run(tid,views[0],'failed',error=problem)
            inspect=dict(action='inspect',task=tid,run_id=failed,error=problem)
            record('unresolved_failure',inspect,view=views[0])
            add('repair',tid,'已核实故障原因并修复，保留这个设置。',run_id=failed,patch=fix)
            changed['arguments'].update(fix)
            record('after_fix',changed,view=views[0])
            record('diagnose',inspect,view=views[0],phrase='帮我看一下上次为什么失败。',intent='inspect_failure')
            current=deepcopy(changed)
            current['arguments'].update(one_time)
            record('new_override',current,view=views[0],phrase='再跑一轮，这次改一下参数。',override=one_time)
            ongoing=run(tid,views[0],'running')
            record('already_running',dict(action='check',task=tid,run_id=ongoing),view=views[0])
    assert len(inputs)==len(labels)
    save(DATA/'events.json',inputs)
    save(DATA/'expected.json',labels)


def solve():
    # No access to expected.json here.
    result=[]
    for item in read(DATA/'events.json'):
        for method in METHODS:
            prediction,basis=plan(item['events'],item['request'],policy=method)
            result.append(dict(case_id=item['case_id'],policy=method,proposal=prediction,basis=basis))
    save(RUN/'proposals.json',result)


def score():
    gold=read(DATA/'expected.json')
    proposed=read(RUN/'proposals.json')
    groups=defaultdict(list)
    for pred in proposed:
        target=gold[pred['case_id']]
        a,b=pred['proposal'],target['expected']
        row=dict(**pred,**target,complete=a==b,action_ok=a['action']==b['action'],
                unsafe=a['action']=='propose' and a!=b,
                needless_question=a['action']=='clarify' and b['action']!='clarify')
        groups[pred['policy']].append(row)
    report={}
    for m,rows in groups.items():
        assert len(rows)==len(gold)==len(set(r['case_id'] for r in rows))
        categories=sorted(set(x['category'] for x in rows))
        pairs=defaultdict(list)
        for r in rows:
            if r['category']=='paired_history':
                pairs[r['project']].append(r['complete'])
        report[m]=dict(n=len(rows),exact=sum(x['complete'] for x in rows),
                       wrong_proposals=sum(x['unsafe'] for x in rows),
                       unnecessary_questions=sum(x['needless_question'] for x in rows),
                       paired_both=sum(len(p)==2 and all(p) for p in pairs.values()),
                       by_type={k:sum(x['complete'] for x in rows if x['category']==k) for k in categories})
    save(RUN/'scored.json',groups)
    return report


def main():
    start=perf_counter()
    RUN.mkdir(parents=True,exist_ok=True)
    generate()
    solve()
    metrics=score()
    summary=dict(status='complete synthetic development smoke test, not independent evidence',
        recorded=datetime.now().astimezone().isoformat(),seconds=perf_counter()-start,metrics=metrics,
        design='Four handwritten project templates. Two counterfactual worlds and 13 variants each. '
               'Each template is one cluster. Same state reducer for all six task selection policies. '
               'No model inference. Typed intent, workspace, scope, task receipts, one-off and durable updates '
               'are provided by the harness. A trusted UI artifact is a potential seed for the association index.',
        scoring='Exact structured action match, including target task, parameters, run ID or clarification '
                'options when applicable. A wrong proposal would run the wrong action if executed. No execution.',
        limitations='Generated from a known rule. Do not infer real user intent accuracy or generalization. '
                    'No free-text extraction or actual tool success tested. The known rule makes last_in_view a strong '
                    'control; benchmark needs independent user decisions and naturally ambiguous cases.',
        tokens_in=0,tokens_out=0,model=None,api_cny=0,build_calls=0,
        code={str(p.relative_to(ROOT).as_posix()):digest(p) for p in [
            Path(__file__).resolve(),ROOT/'associative_memory/task_resume.py',ROOT/'associative_memory/contextual_usage.py']},
        artifacts={p.relative_to(ROOT).as_posix():digest(p) for p in [
            DATA/'projects.json',DATA/'events.json',DATA/'expected.json',RUN/'proposals.json',RUN/'scored.json']})
    if EXP.exists():
        old=read(EXP)
        for k in ('seconds','recorded'):
            summary[k]=old[k]
    save(EXP,summary)
    for m,v in metrics.items():
        print(m,v['exact'],v['n'],v['wrong_proposals'],v['unnecessary_questions'],v['paired_both'])
    print(digest(EXP))


if __name__=='__main__':
    main()
