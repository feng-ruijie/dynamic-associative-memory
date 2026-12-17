"""Distinguish which records were retrieved from what the 4B model actually returned."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from scripts.return_study.grade import read_answers, exact, parse, compare
from .build import values, ROLES
from .fit import RUN, sha, read, save, receipt, now


def evaluate():
    begin = perf_counter()
    folder = RUN/'operator'
    answers,generation = read_answers(folder)
    setup = read(folder/'setup.json')
    assert setup['script']==sha(Path(__file__).with_name('build.py'))
    labels = read(folder/'labels.json')
    rows = read(folder/'input.json')
    predictions = read(folder/'forecasts.json')
    evidence = read(folder/'evidence.json')
    jobs = {(e['key'],e['method']):e['job'] for e in evidence}
    assert len(set(jobs.values()))==len(jobs)==len(answers)
    scored = []
    for label,record,output in zip(labels,rows,predictions,strict=True):
        key = label['key']
        assert record['key']==output['key']==key
        item = dict(label,results={})
        for arm,ids in output['retrieved'].items():
            correct = ids==label['ids']
            decision = dict(retrieved=correct,role_hits=sum(ids[k]==label['ids'][k] for k in ROLES))
            if arm in setup['arms']:
                job = jobs[key,arm]
                raw = answers[job]
                generated = parse(raw['output'])
                valid = raw['finish']=='eos'
                target = label['truth']
                induced = values(record['inputs'],ids,label['override'])
                hit = valid and exact(generated,target)
                decision.update(job=job,plan=hit,invalid=generated is None,
                    faithful=valid and exact(generated,induced),missed_after_retrieval=correct and not hit,
                    chance=hit and not correct,input_tokens=raw['input_tokens'],output_tokens=raw['output_tokens'],
                    cap=not valid,worker_error=correct and (not generated or generated.get('workers')!=target['workers']))
            item['results'][arm] = decision
        item['all_supported'] = not output['trace']['missing']
        scored.append(item)
    save(folder/'scored.json',scored)
    stats = {}
    for kind in ('all',*setup['scenarios']):
        part = [r for r in scored if kind=='all' or r['scenario']==kind]
        methods = {}
        for arm in scored[0]['results']:
            pairs = defaultdict(list)
            for row in part:
                pairs[row['pair']].append(row['results'][arm])
            s = {k:sum(row['results'][arm][k] for row in part)
                 for k in part[0]['results'][arm] if k!='job'}
            for metric in ['retrieved']+(['plan'] if arm in setup['arms'] else []):
                s['both_'+metric] = sum(all(item[metric] for item in block) for block in pairs.values())
            methods[arm] = s
        confident = [r['results']['local'] for r in part if r['all_supported']]
        panel = dict(n=len(part),methods=methods,confident=len(confident),
                     confident_hits=sum(r['retrieved'] for r in confident))
        if kind=='all':
            for metric in ('retrieved','plan'):
                panel[metric+'_delta_pp'] = {arm:compare([r['results']['local'][metric] for r in part],
                    [r['results'][arm][metric] for r in part],part) for arm in methods
                    if arm!='local' and (metric=='retrieved' or arm in setup['arms'])}
        stats[kind] = panel
        print(kind,len(part),[(k,methods[k]['retrieved'],methods[k]['plan']) for k in setup['arms']])
    receipt(folder/'results.json',dict(done=now(),seconds=perf_counter()-begin,results=stats,
            verification=sha(folder/'scored.json'),script=sha(Path(__file__)),decode_seconds=generation,
            model=read(folder/'environment-0.json'),cost=read(folder/'finished.json')))


if __name__=='__main__':
    assert __debug__
    evaluate()
