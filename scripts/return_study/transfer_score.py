"""Strict downstream score. Never infer an intended action from an invalid model answer."""
from collections import Counter, defaultdict
from time import perf_counter
from pathlib import Path
from associative_memory import task_resume
from .paths import read, save, now, sha, receipt
from .tune import TARGET
from .grade import parse, read_answers, exact, compare
from .plans import clean


def decode(row, candidates, *, parse_only):
    item = parse(row['output'])
    if (row['finish']!='eos' or not item or set(item)!={'task','intent','workers'}
            or item['intent'] not in ('repeat','inspect_failure')
            or (item['workers'] is not None and (type(item['workers']) is not int or item['workers']<=0))
            or (item['task'] is not None and (parse_only or item['task'] not in candidates))):
        return None
    return item


def plan(entry, intent, task):
    if not intent:
        return None
    if not task:
        return dict(action='clarify')
    override = {} if intent['workers'] is None else {'workers':intent['workers']}
    request = dict(entry['request'],intent=intent['intent'],task=task,override=override)
    return clean(task_resume.plan(entry['events'],request,policy='ask')[0])


def analyse(rows, arms, comparators):
    panels = {'all':rows,'resolvable':[r for r in rows if r['target'] is not None],
              'ambiguous':[r for r in rows if r['target'] is None]}
    for key in ('scenario','action'):
        for name in sorted({row[key] for row in rows}):
            panels[key+'/'+name] = [row for row in rows if row[key]==name]
    results = {}
    for panel,subset in panels.items():
        items = {}
        for arm in arms:
            count = Counter()
            twins = defaultdict(list)
            for row in subset:
                item = row['result'][arm]
                count.update({k:int(item[k]) for k in ('correct','invalid','answered','wrong_task','over_ask',
                                                       'wrong_plan','select','under_ask')})
                twins[row['pair']].append(item['correct'])
            items[arm] = dict(count,both=sum(len(v)==2 and all(v) for v in twins.values()),
                              pairs=sum(len(v)==2 for v in twins.values()))
        comp = {}
        if panel in ('all','resolvable','ambiguous'):
            for other in comparators:
                comp[other] = compare([r['result']['adaptive']['correct'] for r in subset],
                                      [r['result'][other]['correct'] for r in subset],subset)
        results[panel] = dict(n=len(subset),arms=items,comparison=comp)
    return results


def main():
    start = perf_counter()
    answers,elapsed = read_answers(TARGET)
    spec = read(TARGET/'setup.json')
    inputs = read(TARGET/'input.json')
    actions = read(TARGET/'forecasts.json')
    labels = read(TARGET/'labels.json')
    index = {(r['key'],r['method']):r['job'] for r in read(TARGET/'evidence.json')}
    assert len(set(index.values()))==len(index)==len(answers)
    rows = []
    token = defaultdict(Counter)
    for entry,forecast,label in zip(inputs,actions,labels,strict=True):
        key = entry['key']
        assert forecast['key']==label['key']==key
        ids = [e['task'] for e in entry['events'] if e['kind']=='register']
        y = label['truth']
        true = y.get('task')
        row = dict(key=key,pair=label['pair'],domain=label['domain'],scenario=label['scenario'],
                   action=y['action'],target=true,result={})
        readings = {}
        for arm in spec['arms']:
            raw = answers[index[key,arm]]
            readings[arm] = decoded = decode(raw,ids,parse_only=(arm=='parse'))
            token[arm].update(input_tokens=raw['input_tokens'],output_tokens=raw['output_tokens'],
                              invalid=int(decoded is None),cap=int(raw['finish']=='length'),
                              intent=int(bool(decoded and decoded['intent']==label['intent'])),
                              fields=int(bool(decoded and decoded['intent']==label['intent']
                                              and decoded['workers']==label['override'].get('workers'))))
        cases = {arm:(readings['parse'],task) for arm,task in forecast['actions'].items()}
        cases.update({'reader_'+arm:(info,info['task'] if info else None)
                      for arm,info in readings.items() if arm!='parse'})
        for arm,(intent,task) in cases.items():
            picked = plan(entry,intent,task)
            hit = exact(picked,y)
            row['result'][arm] = dict(plan=picked,correct=hit,invalid=not intent,
                answered=bool(intent and task),wrong_task=bool(intent and task and task!=true),
                over_ask=bool(intent and not task and true),under_ask=bool(intent and task and not true),
                select=bool(intent and task and task==true),wrong_plan=bool(intent and task==true and not hit))
        rows.append(row)
    save(TARGET/'scored.json',rows)
    methods = list(rows[0]['result'])
    results = analyse(rows,methods,['joint','last_joint','routine','stable','no_pair','uncapped','shuffled',
                                    'reader_joint','reader_full','reader_summary'])
    receipt(TARGET/'results.json',dict(results=results,token=token,done=now(),seconds=perf_counter()-start,
            script=sha(Path(__file__)),verification=sha(TARGET/'scored.json'),generation_seconds=elapsed,
            model=read(TARGET/'environment-0.json'),cost=read(TARGET/'finished.json')))
    for k,v in results.items():
        print(k,v['n'],*(v['arms'][m]['correct'] for m in ('joint','routine','adaptive','reader_joint',
                                                         'reader_summary','reader_full')))
    print(dict(token))


if __name__=='__main__':
    main()
