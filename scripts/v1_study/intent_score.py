"""Strict classification. Abstention by invalid output cannot earn clarify credit."""
from collections import Counter
from pathlib import Path
from time import perf_counter
from associative_memory.v1 import intent as it
from .common import RUN,ROOT,files,now,read,sha,save,receipt,verify_reader
from scripts.return_study.grade import parse,compare


def prediction(name,row):
    if name in ('code','json'):
        out=it.parse_model(row['output'],format=name,finished=row['finish']=='eos')
        return 'invalid' if out.reason else out.action
    if name in ('legacy','reversed','clear_pair'):
        d=parse(row['output'])
        if not d or set(d)!={'intent','workers'} or d['intent'] not in it.INTENTS[:2]:
            return 'invalid'
        if d['workers'] is not None and (type(d['workers']) is not int or d['workers']<1):
            return 'invalid'
        return d['intent'] if row['finish']=='eos' else 'invalid'
    raise ValueError(name)


def run(folder):
    t=perf_counter()
    rows,cost=verify_reader(folder)
    cases=read(folder/'labels.json')
    assert read(folder/'setup.json')['protocol']['reference']==sha(folder/'labels.json')
    entries=read(folder/'evidence.json')
    by_id={r['id']:r for r in cases}
    counts={}
    accounting={}
    for row in cases:
        row['pred']={'local':it.local_intent(row['text']).action}
    for link in entries:
        method=link['method']
        value=rows[link['job']]
        item=by_id[link['key']]
        assert method not in item['pred']
        item['pred'][method]=prediction(method,value)
        accounting.setdefault(method,Counter()).update(n=1,input_tokens=value['input_tokens'],
                     output_tokens=value['output_tokens'],cap=int(value['finish']!='eos'))
    for subset,part in [('all',cases),('two_actions',[r for r in cases if r['expected'] in it.INTENTS[:2]])]:
        stats={}
        for method in sorted(set.intersection(*(set(r['pred']) for r in part))):
            valid=[r['pred'][method] for r in part]
            hits=sum(r['expected']==v for r,v in zip(part,valid))
            stats[method]=dict(n=len(part),correct=hits,outputs=dict(Counter(valid)),
                confusion=dict(Counter(r['expected']+'/'+v for r,v in zip(part,valid))))
            print(subset,method,hits,'/',len(part),stats[method]['outputs'])
        counts[subset]=stats
    save(folder/'scores.json',cases)
    receipt(folder/'report.json',dict(done=now(),seconds=perf_counter()-t,counts=counts,tokens=accounting,
            verification=sha(folder/'scores.json'),raw=cost,source=sha(Path(__file__)),
            protocol='All first completions. Invalid outputs score zero. Prefix variants are not independent.'))


if __name__=='__main__':
    assert __debug__
    run(RUN/'intent-dev')
