"""Separate deterministic context retrieval from reader and state recovery errors."""
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from time import perf_counter

from associative_memory import routine, task_resume
from .grade import exact
from .paths import sha, now, save, read, receipt
from .worlds import OUT


def clean(plan):
    action = plan.copy()
    action.pop('output',None)
    action.pop('error',None)
    action.pop('options',None)
    return action


def plan_all(events,q,seed):
    # State records were emitted per task after day 8. Replay them by event time.
    events = sorted(events,key=lambda r:r['time'])
    project = q['project']
    tasks,_,h = task_resume._replay([e for e in events if e['time']<q['time']],project)
    def choose(t):
        return clean(task_resume.plan(events,q if t is None else dict(q,task=t),policy='ask')[0])
    def votes(items):
        common = Counter(e['task'] for e in items).most_common()
        if not common or (len(common)>1 and common[0][1]==common[1][1]):
            return None
        return common[0][0]
    def same(e):
        return e.get('view')==q.get('active_view') and e.get('context')==q.get('context')
    both = [e for e in h if same(e)]
    answers = {k:clean(task_resume.plan(events,q,policy=k)[0]) for k in
               ('last','last_in_view','frequency','association','ask')}
    answers['joint_count'] = choose(votes(both))
    answers['joint_latest'] = choose(both[-1]['task'] if both else None)
    answers['context_count'] = choose(votes([e for e in h if e.get('context')==q.get('context')]))
    trial, trace = routine.suggest(events,q,threshold=.7)
    answers['routine'] = clean(trial)
    answers['routine_low'] = clean(routine.suggest(events,q,threshold=.5)[0])
    entries = [(r['view'],r['context']) for r in h]
    Random(seed+1927).shuffle(entries)
    assoc = {r['id']:k for r,k in zip(h,entries)}
    fake = [dict(e,view=assoc[e['id']][0],context=assoc[e['id']][1]) if e['id'] in assoc else e
            for e in events]
    answers['shuffled'] = clean(routine.suggest(fake,q,threshold=.7)[0])
    return dict(plans=answers,confidence=trace.distribution,weights=trace.weights,evidence=list(trace.evidence))


def evaluate():
    begin = perf_counter()
    rows = read(OUT/'input.json')
    labels = read(OUT/'labels.json')
    output = {}
    for row,label in zip(rows,labels,strict=True):
        assert row['key']==label['key']
        output[row['key']] = plan_all(row['events'],row['request'],label['pair'])
    save(OUT/'plans.json',output)
    stats = defaultdict(lambda:defaultdict(Counter))
    for label in labels:
        truth = label['truth']
        for arm, answer in output[label['key']]['plans'].items():
            for scope in ('all',label['scenario'],('ask_cases' if 'task' not in truth else 'resolved_cases')):
                c = stats[scope][arm]
                c['n'] += 1
                c['correct'] += int(exact(answer,truth))
                c['asked'] += int(answer['action']=='clarify')
                c['wrong_selection'] += int(answer['action']!='clarify' and answer.get('task')!=truth.get('task'))
                c['wrong_state'] += int(answer.get('task')==truth.get('task') and not exact(answer,truth))
    for g,arms in stats.items():
        print(g,arms['routine']['n'],*(arms[k]['correct'] for k in ('last','association','joint_count','joint_latest',
                 'routine_low','routine','shuffled')))
    receipt(OUT/'plans.results.json',dict(done=now(),seconds=perf_counter()-begin,
            script=sha(Path(__file__)),routine=sha(Path(routine.__file__)),results=stats,
            note='Post-design deterministic comparator, no operator outputs used. Fixed .7 threshold, .5 sensitivity. '
                 'Initial replay rejected state events grouped per task. Sorted by time before journal replay. '
                 'No evidence, labels, prompts, or model outputs changed.'))


if __name__=='__main__':
    evaluate()
