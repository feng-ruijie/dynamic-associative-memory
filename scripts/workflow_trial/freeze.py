"""Derive closed-set tool-resumption probes from public interaction records.

Each source fragment remains internally ordered. An existing, different task
from the same public session interrupts the prefix of the target workflow.
No target assistant messages, argument values or future same-task turns are
exported. This is not the original Mem2ActBench evaluation.
"""
import hashlib
import json
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
import random
import re
from time import perf_counter

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/agent-workflows-20261214'
SOURCE=RUN/'Mem2ACT_conversation.jsonl'
CHECKSUM='8ab30dfb7b2a7455bd5b84250c03b48ebe5cc377a2b5ca03a196bf471c9bdca2'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def key(t):
    return hashlib.sha256(t.encode()).hexdigest()[:20]


def partition(i):
    value=hashlib.sha256(('workflow-01-'+str(i)).encode()).hexdigest()
    return 'dev' if i<=100 or int(value,16)%4==0 else 'hold'


def save(p,data):
    if p.exists():
        if json.loads(p.read_bytes())!=data:
            raise ValueError(f'Output already exists: {p}')
        return
    with p.open('x',encoding='utf8',newline='\n') as f:
        json.dump(data,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def schema(value):
    for _ in range(2):
        if not isinstance(value,str):break
        try:
            value=json.loads(value)
        except ValueError:
            return []
    return sorted(value) if isinstance(value,dict) else []


def tasks(session):
    groups=defaultdict(list)
    for t in session['turns']:
        g=groups[t['source_id']]
        if t['role']=='user':
            g.append(dict(message=t['content'],actions=[]))
        for call in t.get('tool_calls') or []:
            f=call['function']
            g[-1]['actions'].append(dict(name=str(f['name']),keys=schema(f.get('arguments'))))
    return groups


def cut(session):
    groups=tasks(session)
    for focus,rows in groups.items():
        rest=[k for k,v in groups.items() if k!=focus and any(t['actions'] for t in v)]
        if not rest:continue
        for j,target in enumerate(rows):
            if not target['actions'] or j==0: continue
            earlier=rows[:j]
            actual=target['actions'][0]['name']
            if not any(a['name']==actual for r in earlier for a in r['actions']):continue
            marker=key('/'.join([session['session_id'],focus,str(j)]))
            rng=random.Random(marker)
            distractors=list(rest)
            rng.shuffle(distractors)
            before=rng.randrange(len(distractors))
            schedule=distractors[:before]+[focus]+distractors[before:]
            # The original source ID and its position are hidden from all policies.
            history=[(earlier if name==focus else groups[name]) for name in schedule]
            roster=sorted({a['name'] for g in history for r in g for a in r['actions']})
            if len(roster)<2:continue
            rng.shuffle(roster)
            yield dict(id=marker,query=target['message'],history=history,tools=roster),dict(
                id=marker,source=focus,session=session['session_id'],offset=j,actual=actual,
                role=target['actions'][0]['name'] in target['message'],n_calls=len(target['actions']),
                tasks=len(schedule),focus_index=before,prior_task_options=len(
                    {a['name'] for t in earlier for a in t['actions']}))


def freeze():
    start=perf_counter()
    assert sha(SOURCE)==CHECKSUM
    data=defaultdict(list); answers=defaultdict(list)
    source_ids=set(); sessions=set()
    for i,line in enumerate(SOURCE.read_text(encoding='utf8').splitlines()):
        s=json.loads(line)
        assert s['session_id'] not in sessions
        sessions.add(s['session_id'])
        tasks_here=set(t['source_id'] for t in s['turns'])
        assert source_ids.isdisjoint(tasks_here)
        source_ids.update(tasks_here)
        group=partition(i)
        for row,answer in cut(s):
            assert row['tools'].count(answer['actual'])==1
            assert row['history'][answer['focus_index']]==tasks(s)[answer['source']][:answer['offset']]
            data[group].append(row)
            answers[group].append(answer)
    ids=[r['id'] for subset in data.values() for r in subset]
    assert len(set(ids))==len(ids)
    split={}
    for g in ('dev','hold'):
        random.Random(5127).shuffle(data[g])
        save(RUN/(g+'.inputs.json'),data[g])
        save(RUN/(g+'.targets.json'),answers[g])
        split[g]=dict(n=len(data[g]),clusters=len(set(y['session'] for y in answers[g])),
              inputs=sha(RUN/(g+'.inputs.json')),targets=sha(RUN/(g+'.targets.json')),
              explicit_names=sum(y['role'] for y in answers[g]),
              total_actions=sum(len(x['tools']) for x in data[g]),
              several_prior_tools=sum(y['prior_task_options']>=2 for y in answers[g]))
    plan=dict(source=CHECKSUM,revision='c935c65be9aa19c930b60657c0c4b2b7ea13a34a',
          scope='Offline workflow resumption replay derived exclusively from the published interaction corpus. '
                'No execution of any tool or user instruction. No QA file used. Split by parent session using '
                'SHA256(workflow-01- + zero-based row) mod 4; first 101 sessions and residue zero are development.',
          primary='Exact first tool name after interruption on all eligible held-out observations. Score top-1. '
                  'Bootstrap parent sessions. Same input, candidate roster, encoder and memory budget in all arms.',
          eligibility='At least one prior invocation of the target tool within this source, at least two candidate '
                      'tools and an intervening source with a call. Preserve all such queries and IDs. '
                      'Select first invocation following the user turn even if more tools are called afterward.',
          limitations='The interruptions are simulated; no claim of observed user task switches. Restricted to known-tool '
                      'reuse. Source grouping visible as past episode boundaries. No focus ID or target parameters supplied. '
                      'Session-level counts were checked for viability before freezing; test inputs not used to select weights.',
          versions=split,unique_sources=len(source_ids),sessions=len(sessions),script=sha(Path(__file__)),
          cross_question_texts=len({r['query'].casefold().strip() for r in data['dev']} &
                                   {r['query'].casefold().strip() for r in data['hold']}),
          recorded=datetime.now().astimezone().isoformat(),seconds=perf_counter()-start)
    if (RUN/'data.json').exists():
        for k in ('recorded','seconds'):
            plan[k]=json.loads((RUN/'data.json').read_bytes())[k]
    save(RUN/'data.json',plan)
    print(split,sha(RUN/'data.json'))


if __name__=='__main__':
    freeze()
