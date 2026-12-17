"""Deterministic plan and pair scoring for raw BF16 outputs. No answer-conditioned repair."""
from pathlib import Path
from collections import Counter, defaultdict
from time import perf_counter
import json
import numpy as np
from .paths import read, sha, save, receipt, now
from .worlds import OUT


def parse(raw):
    def unique(items):
        result = {}
        for k,v in items:
            if k in result:
                raise ValueError('Duplicate field')
            result[k] = v
        return result
    try:
        value = json.loads(raw,object_pairs_hook=unique,parse_constant=lambda _: None)
    except (ValueError,TypeError):
        return None
    return value if type(value) is dict else None


def exact(item,truth):
    return json.dumps(item,sort_keys=True)==json.dumps(truth,sort_keys=True)


def read_answers(folder):
    setup = read(folder/'setup.json')
    lock = read(folder/'lock.json')
    final = read(folder/'finished.json')
    assert final['lock']==sha(folder/'lock.json') and final['raw']==sha(folder/'raw.jsonl')
    assert (folder/'read.exit').read_text().strip()=='0'
    assert lock['setup']==sha(folder/'setup.json')
    assert lock['reader']==sha(Path(__file__).with_name('reader.py'))
    assert all(sha(folder/k)==d for k,d in setup['hashes'].items())
    answers = {}
    batches = []
    for line in (folder/'raw.jsonl').read_text(encoding='utf8').splitlines():
        batch = json.loads(line)
        assert batch['lock']==final['lock']
        batches.append(batch['seconds'])
        for row in batch['rows']:
            assert row['key'] not in answers and len(row['raw_ids'])==row['output_tokens']
            assert row['input_tokens']<=batch['width']<=lock['context']-lock['max_new_tokens']
            answers[row['key']] = row
    assert set(answers)=={j['key'] for j in read(folder/'jobs.json')['tasks']}
    assert len(answers)==setup['calls']==final['n']
    assert all(sum(r[k] for r in answers.values())==final[k] for k in ('input_tokens','output_tokens'))
    return answers,sum(batches)


def compare(a,b,rows,seed=20261215):
    by_group = defaultdict(list)
    for first,second,row in zip(a,b,rows,strict=True):
        by_group[row['domain']].append(int(first)-int(second))
    matrix = np.array([[sum(group),len(group)] for group in by_group.values()])
    s = np.random.default_rng(seed).integers(0,len(matrix),size=(10000,len(matrix)))
    bootstrap = matrix[s].sum(axis=1)
    return dict(gain_pp=100*float(matrix[:,0].sum()/matrix[:,1].sum()),
                interval=np.percentile(100*bootstrap[:,0]/bootstrap[:,1],[2.5,97.5]).tolist(),
                domain_groups=len(matrix),wins=sum(bool(i and not j) for i,j in zip(a,b)),
                losses=sum(bool(j and not i) for i,j in zip(a,b)))


def grade(folder=OUT):
    begin = perf_counter()
    answers,elapsed = read_answers(folder)
    setup = read(folder/'setup.json')
    cases = read(folder/'labels.json')
    methods = setup['arms']
    evidence = read(folder/'evidence.json')
    links = {(e['key'],e['method']):e['job'] for e in evidence}
    assert len(set(links.values()))==len(links)==len(answers)
    table = []
    for case in cases:
        y = case['truth']
        demand = y['action']!='clarify'
        record = dict(case)
        record['arms'] = {}
        for arm in methods:
            job = links[case['key'],arm]
            raw = answers[job]
            value = parse(raw['output'])
            choice = bool(value and 'task' in y and value.get('task')==y['task'])
            record['arms'][arm] = dict(job=job,parsed=value is not None,exact=exact(value,y),task=choice,
                demanded=demand,asked=bool(value and value.get('action')=='clarify'),
                operation=bool(value and y['action']==value.get('action')),
                input_tokens=raw['input_tokens'],output_tokens=raw['output_tokens'],cap=raw['finish']=='length')
        table.append(record)
    save(folder/'scored.json',table)
    groups = dict(all=table, resolvable=[r for r in table if 'task' in r['truth']],
                  ambiguous=[r for r in table if 'task' not in r['truth']])
    for label in ('scenario','action'):
        for k in set((r if label=='scenario' else r['truth'])[label] for r in table):
            groups[label+'/'+k]=[r for r in table if (r if label=='scenario' else r['truth'])[label]==k]
    result = {}
    for name,rows in groups.items():
        stats = {}
        if not rows:
            continue
        for key in methods:
            block = [r['arms'][key] for r in rows]
            pairs = defaultdict(list)
            for r,record in zip(rows,block,strict=True):
                pairs[r['pair']].append(record['exact'])
            stats[key] = {col:sum(e[col] for e in block) for col in
                          ('parsed','exact','task','asked','operation','input_tokens','output_tokens','cap')}
            stats[key].update(both_correct=sum(len(z)==2 and all(z) for z in pairs.values()),
                              complete_pairs=sum(len(z)==2 for z in pairs.values()))
        result[name] = dict(n=len(rows),arms=stats)
        if name in ('all','resolvable','ambiguous'):
            candidate = setup.get('candidate','adaptive')
            result[name]['comparison'] = {arm:compare([r['arms'][candidate]['exact'] for r in rows],
                [r['arms'][arm]['exact'] for r in rows],rows) for arm in methods if arm!=candidate}
        print(name,len(rows),*(stats[k]['exact'] for k in methods))
    print(*methods)
    receipt(folder/'results.json',dict(done=now(),seconds=perf_counter()-begin,results=result,
            verification=sha(folder/'scored.json'),script=sha(Path(__file__)),decode_seconds=elapsed,
            model=read(folder/'environment-0.json'),cost=read(folder/'finished.json')))


if __name__=='__main__':
    assert __debug__
    grade()
