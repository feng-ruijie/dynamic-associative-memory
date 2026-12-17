"""Exact conditional permutation check for the synthetic development fixtures."""
from collections import Counter,defaultdict
from copy import deepcopy
from datetime import datetime
from itertools import combinations
from statistics import mean
from time import perf_counter

from .task_resume_dev import read, save, ROOT, DATA, RUN, EXP, digest
from associative_memory.task_resume import plan


def assignments(case):
    valid=[e for e in case['events'] if e['project']==case['request']['project'] and e['kind']=='run'
           and e['status']=='ok' and e.get('accepted') and not e.get('once')]
    values=sorted({e['view'] for e in valid})
    if len(values)==1:
        yield case['events']
        return
    assert len(values)==2
    n=sum(r['view']==values[0] for r in valid)
    for first in combinations(range(len(valid)),n):
        edits={e['id']:values[int(i not in first)] for i,e in enumerate(valid)}
        yield [dict(e,view=edits[e['id']]) if e['id'] in edits else e for e in case['events']]


def main():
    start=perf_counter()
    cases=read(DATA/'events.json')
    gold=read(DATA/'expected.json')
    rows=[]
    bytype=defaultdict(list)
    for x in cases:
        key=x['case_id']
        expected=gold[key]['expected']
        results=Counter()
        for seq in assignments(x):
            action,_=plan(seq,x['request'],policy='association')
            outcome='correct' if action==expected else ('incorrect_proposal' if action['action']=='propose' else 'other')
            results[outcome]+=1
        row=dict(id=key,category=gold[key]['category'],permutations=sum(results.values()),results=results,
                 exact=results['correct']/sum(results.values()))
        rows.append(row)
        bytype[row['category']].append(row['exact'])
    path=RUN/'exhaustive-permutation.json'
    save(path,rows)
    summary=dict(status='Post hoc control diagnostic. All original rows and outcomes retained.',
        recorded=datetime.now().astimezone().isoformat(),seconds=perf_counter()-start,
        setup='For each example permute only the links between view and accepted reusable runs. Fix task '
              'counts, order, marginal view frequency, state changes and request. Enumerate all distinct '
              'assignments including the original. Average within each example before averaging examples. '
              'No significance test or natural traffic estimate. One-view ties cannot be shuffled.',
        n=len(rows),counts=dict(Counter(str(x['permutations']) for x in rows)),
        expected_correct=sum(x['exact'] for x in rows),by_category={k:mean(v) for k,v in bytype.items()},
        tokens_in=0,tokens_out=0,model_calls=0,api_cny=0,build_calls=0,primary=digest(EXP),
        artifacts={path.relative_to(ROOT).as_posix():digest(path)})
    dest=EXP.with_name('task-resume-permutation-20261214.json')
    if dest.exists():
        saved=read(dest)
        for k in ('recorded','seconds'):
            summary[k]=saved[k]
    save(dest,summary)
    print(summary['counts'],summary['expected_correct'],summary['by_category'],digest(dest))


if __name__=='__main__':
    main()
