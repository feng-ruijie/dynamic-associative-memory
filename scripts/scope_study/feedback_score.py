"""Causal paired retention analysis with simulated confirmations, no self-reinforcement."""
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter
import numpy as np
from .feedback import OUT,MODES,HORIZON,cu,read,sha,now
from scripts.return_study.grade import read_answers,parse
from scripts.return_study.score import compare
from scripts.return_study.paths import receipt,save


def decode(raw):
    item=parse(raw['output'])
    if raw['finish']!='eos' or not item or set(item)!={'region','days'} or item['region'] not in ('project','page'):
        return None
    if item['days'] is not None and (type(item['days']) is not int or item['days']<=0):
        return None
    return item['region'],item['days']


def setup(case,mode,edit):
    if not edit:
        return None
    region,length=edit
    page=case['view'] if region=='page' else None
    first=case['first']
    planned=cu.Trial('trial',page,case['target'],first,first+length if length else None)
    model=cu.ConditionalUsage(mode)
    for i,(day,where,task) in enumerate(case['history']):
        if day>=first and not model.trials:
            model.apply(planned)
        model.observe(key='p'+str(i),day=day,page=where,item=task)
    return model


def evaluate():
    start=perf_counter()
    assert read(OUT/'setup.json')['implementation']==sha(Path(cu.__file__))
    outputs,elapsed=read_answers(OUT)
    inputrows,labels,links=[read(OUT/name) for name in ('input.json','labels.json','evidence.json')]
    lookup={(e['key'],e['method']):e['job'] for e in links}
    assert len(lookup)==len(outputs)==len(links)
    scores=[]
    health=Counter()
    token=defaultdict(Counter)
    for case,ref in zip(inputrows,labels,strict=True):
        key=case['id']
        assert key==ref['id']
        def job(name):
            r=outputs[lookup[key,name]]
            token[name].update(n=1,inputs=r['input_tokens'],outputs=r['output_tokens'],caps=int(r['finish']=='length'))
            return r
        edit = decode(job('scope'))
        truth=ref['region'],ref['days']
        health['writes']+=1
        health['invalid']+=int(edit is None)
        health['correct']+=int(edit==truth)
        direct=job('first')
        item=parse(direct['output'])
        ok=bool(direct['finish']=='eos' and item and set(item)=={'task'} and
                (item['task'] is None or item['task'] in case['roster']))
        health['invalid_first']+=int(not ok)
        first_answer=item['task'] if ok else 'INVALID'
        prior=None
        for adoption in (False,True):
            policies = {mode:setup(case,mode,edit) for mode in MODES}
            policies.update({'gold_'+k:setup(case,k,truth) for k in ('all','quarantine','confirm','ask_once','ask_quarantine')})
            observed=0
            for index,f in enumerate(ref['followup']):
                correct = ref['third'] if f['exception'] else (ref['new'] if adoption else ref['old'])
                pred={}
                for name,trial in policies.items():
                    if trial is None:
                        pred[name]=dict(item=None,reason='invalid',released=0,excluded=0)
                    else:
                        r=trial.suggest(day=f['day'],page=case['view'],available=case['roster'])
                        pred[name]=dict(item=r.item,reason=r.reason,released=r.released,excluded=r.excluded)
                pred['always_ask']=dict(item=None,reason='ask')
                if not index:
                    pred['direct_first']=dict(item=first_answer,reason='reader')
                if not adoption:
                    if not index:
                        prior=pred
                elif not index:
                    assert prior==pred and correct!=ref['old']
                row=dict(id=key,cluster=ref['cluster'],adoption=adoption,index=index,observed_prior=observed,
                     day=f['day'],will_observe=f['observed'],length=ref['days'],observation=ref['observation'],
                     repeats=ref['repeats'],truth=correct,predictions=pred)
                scores.append(row)
                # Critical ordering: first forecast, then consume the independent outcome if observed.
                if f['observed']:
                    for trial in policies.values():
                        if trial is not None:
                            trial.observe(key='q'+str(index),day=f['day'],page=case['view'],item=correct)
                    observed+=1
    save(OUT/'scored.json',scores)
    result={}
    for part,filter_fn in {
        'all':lambda r:True,'first':lambda r:r['index']==0,'subsequent':lambda r:r['index']>0,
        'no_feedback':lambda r:r['observed_prior']==0, 'with_feedback':lambda r:r['observed_prior']>0,
        'return':lambda r:not r['adoption'],'adopt':lambda r:r['adoption'],
        'short':lambda r:r['length']<=3,'long':lambda r:r['length']>=10,
        'partial':lambda r:r['observation']<1,'complete':lambda r:r['observation']==1,
        'repeated':lambda r:r['repeats']>1}.items():
        subset=[r for r in scores if filter_fn(r)]
        records={}
        costs={}
        for name in [*MODES,'always_ask','gold_all','gold_quarantine','gold_confirm','gold_ask_once','gold_ask_quarantine']+(
                        ['direct_first'] if part=='first' else []):
            chosen=[r['predictions'][name]['item'] for r in subset]
            hit=np.asarray([t==r['truth'] for t,r in zip(chosen,subset)])
            ask=np.asarray([t is None for t in chosen])
            wrong=~(hit|ask)
            loss=5*wrong.astype(float)+ask
            costs[name]=loss
            records[name]=dict(correct=int(hit.sum()),wrong=int(wrong.sum()),asked=int(ask.sum()),
                  coverage=float(1-ask.mean()),cost=float(loss.mean()))
        key='ask_once'
        deltas=compare(subset,{name:costs[key]-cost for name,cost in costs.items() if name!=key},
                       np.ones(len(subset),bool))
        result[part]=dict(n=len(subset),methods=records,cost_delta=deltas)
        print(part,len(subset),*[round(records[k]['cost'],3) for k in ['all','quarantine','confirm','ask_once',
                           'ask_quarantine','always_ask']],flush=True)
    sensitivity={}
    for fraction in (0.,.1,.25,.5,.75,.9,1.):
        sensitivity[str(fraction)]={k:(1-fraction)*v['cost']+fraction*result['adopt']['methods'][k]['cost']
                            for k,v in result['return']['methods'].items()}
    receipt(OUT/'report.json',dict(done=now(),seconds=perf_counter()-start,results=result,
         script=sha(Path(__file__)),source=sha(OUT/'setup.json'),scores=sha(OUT/'scored.json'),
         variants=sensitivity,health=health,cost=read(OUT/'finished.json'),environment=read(OUT/'environment-0.json'),
         generation_seconds=elapsed,tokens=token,
         limits='Matched futures are deliberately balanced. No algorithm can tell the worlds apart before '
                'feedback. The first model decision is shared within a pair. The other days test local memory. '
                'A malformed scope response invokes clarification. Explicit user confirmation is simulated.'))


if __name__=='__main__':
    assert __debug__
    evaluate()
