"""Score all probes on frozen histories; no feedback between probes."""
from collections import Counter,defaultdict
from time import perf_counter
from pathlib import Path
from dataclasses import asdict
from .replay import OUT,dl,sm,read,sha,save,now
from scripts.return_study.grade import compare,read_answers
from scripts.return_study.paths import receipt


def reader(raw,key,n,cards):
    item=dl.parse_object(raw['output'])
    if raw['finish']!='eos' or not item or set(item)!={key}:
        return ['INVALID']*n
    predictions=[item[key]] if key=='task' else item[key]
    if type(predictions) is not list or len(predictions)!=n:
        return ['INVALID']*n
    return [v if v is None or type(v) is str and v in cards else 'INVALID' for v in predictions]


def impact(edit):
    return sm.Edit('ignore') if edit.op=='once' else edit


def run():
    start=perf_counter()
    predictions,elapsed=read_answers(OUT)
    rows,labels,links=[read(OUT/k) for k in ('input.json','labels.json','evidence.json')]
    spec=read(OUT/'setup.json')
    assert spec['resolver']==sha(Path(sm.__file__)) and spec['engine']==sha(Path(dl.__file__))
    mapping={(e['key'],e['method']):e['job'] for e in links}
    assert len(predictions)==len(mapping)==len(links)
    counters=defaultdict(Counter)
    effects=defaultdict(Counter)
    scored=[]
    for item,label in zip(rows,labels,strict=True):
        ident=item['id']
        assert label['id']==ident
        cards,h=item['cards'],item['history']
        def job(k):
            result=predictions[mapping[ident,k]]
            group='single_codes' if k.startswith('edit') else 'single_read' if k.startswith('read') else k
            counters[group].update(calls=1,input_tokens=result['input_tokens'],output_tokens=result['output_tokens'],
                                   caps=int(result['finish']=='length'))
            return result
        def edits(k,n):
            r=job(k)
            return dl.parse_batch(r['output'] if r['finish']=='eos' else '',n)
        truth=label['targets']
        arms={}
        arms['single_read']=[reader(job('read'+str(i)),'task',1,cards)[0] for i in range(4)]
        arms['joint_read']=reader(job('joint_read'),'tasks',4,cards)
        gold=[dl.edit_code(c) for c in label['codes']]
        operations={'typed':gold,'full_codes':edits('full_codes',4),'short_codes':edits('short_codes',4),
                    'single_codes':[edits('edit'+str(i),1)[0] for i in range(4)]}
        reasons={}
        def decide(bundle,**options):
            stream=dl.compile_history(h,bundle)
            return [sm.resolve(stream,cards,day=q['day'],view=q['view'],**options) for q in item['queries']]
        for k,bundle in operations.items():
            rr=decide(bundle)
            arms[k]=[z.target for z in rr]
            reasons[k]=[z.reason for z in rr]
            effects[k].update(exact=sum(u==v for u,v in zip(bundle,gold)),same_effect=sum(
                impact(u)==impact(v) for u,v in zip(bundle,gold)),invalid=sum(u.op=='invalid' for u in bundle),
                operations=len(bundle))
            arms[k+'_strict']=[z.target if z.reason!='invalid' else 'INVALID' for z in rr]
        assert arms['typed']==truth
        for k,options in [('ignore_expiry',{'use_windows':False}),('flatten_pages',{'separate_pages':False})]:
            arms[k]=[z.target for z in decide(operations['full_codes'],**options)]
        all_use=[sm.Event(e['id'],e['day'],e['view'],e['target'],sm.Edit('use')) for e in h]
        arms['daily']=[sm.vote(all_use,q['view']).target for q in item['queries']]
        scored.append(dict(id=ident,domain=label['project'],scenario=label['scenario'],pair=label['pair'],
                       truth=truth,choices=arms,reasons=reasons,
                       operations={k:list(map(asdict,v)) for k,v in operations.items()}))
    save(OUT/'scored.json',scored)
    groups={}
    for group in ('all',*sorted({r['scenario'] for r in scored})):
        part=[row for row in scored if group=='all' or row['scenario']==group]
        repeated=[r for r in part for _ in range(4)]
        summary,correct={},{}
        for k in part[0]['choices']:
            pairs=defaultdict(list)
            wrong=extra=invalid=both=0
            correct[k]=[]
            for r in part:
                matches=[]
                for chosen,target in zip(r['choices'][k],r['truth'],strict=True):
                    ok=chosen==target
                    wrong+=int(not ok and chosen is not None)
                    extra+=int(not ok and chosen is None)
                    invalid+=int(chosen=='INVALID')
                    matches.append(ok)
                both+=int(all(matches))
                pairs[r['pair']].append(all(matches))
                correct[k].extend(matches)
            summary[k]=dict(correct=sum(correct[k]),wrong=wrong,extra=extra,invalid=invalid,
                           cost=(wrong*5+extra)/len(repeated),all_four=both,both_worlds=sum(all(p) for p in pairs.values()))
        groups[group]=dict(n=len(repeated),episodes=len(part),stats=summary)
        if group=='all':
            groups[group]['paired_pp']={k:compare(correct['full_codes'],v,repeated) for k,v in correct.items()
                                        if k!='full_codes'}
        print(group,len(repeated),*[summary[k]['correct'] for k in ('daily','joint_read','single_read','full_codes',
                                                          'short_codes','single_codes')])
    receipt(OUT/'report.json',dict(done=now(),seconds=perf_counter()-start,groups=groups,edits=effects,
             token=counters,environment=read(OUT/'environment-0.json'),decode_seconds=elapsed,
             cost=read(OUT/'finished.json'),code=sha(Path(__file__)),verification=sha(OUT/'scored.json'),
             note='Operational scope safety plus strict sensitivity when an invalid write triggers clarification. '
                  'Malformed direct outputs always fail. No rewriting or regeneration. Counts include both worlds.'))


if __name__=='__main__':
    assert __debug__
    run()
