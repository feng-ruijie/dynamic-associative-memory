"""Verify each forecast with a second local execution, plus evaluation against the sampled actions."""
import json,gzip,sys
from time import perf_counter
from pathlib import Path
import numpy as np
from .replicate import OUT,now,sha,read
from .noise_run import forecast
from .postcontrols import compare_choices
from scripts.return_study.score import compare
from scripts.return_study.paths import receipt
from associative_memory.retention import Retention

POLICY='650776a35405f4702f0327f0c2e500e11a6d139bdd2f08b630169092045b59e4'
LOCK='60febd28c17b815b8915a94599edf8b485be9b684cd60cb3defc975c14b12ab2'


def main():
    t=perf_counter()
    spec=read(OUT/'lock.json')
    final=read(OUT/'done.json')
    assert (OUT/'run.exit').read_text().strip()=='0' and sha(OUT/'lock.json')==final['lock']==LOCK
    assert sha(OUT/'policy.json')==POLICY
    threshold=read(OUT/'policy.json')['chosen']['threshold']
    assert sha(OUT/'results.gz')==final['output'] and sha(OUT/'labels.json')==spec['labels']
    assert sha(OUT/'streams.gz')==spec['files']['streams.gz']
    out=[]
    dif=0.
    with gzip.open(OUT/'streams.gz','rt') as src,gzip.open(OUT/'results.gz','rt') as processed:
        for x,p,y in zip(src,processed,read(OUT/'labels.json'),strict=True):
            row=json.loads(x)
            result=json.loads(p)
            assert row['id']==result['id']==y['id']
            again=forecast(row,spec['params'])
            live=Retention(row['tasks'],list(map(tuple,row['prior'])),row['temporary'])
            for i,(a,b,true) in enumerate(zip(result['answers'],again['answers'],y['actual'],strict=True)):
                assert a['choices']==b['choices'] and a['confirmed']==b['confirmed']
                dif=max(dif,max(abs(u-b['distribution'][k]) for k,u in a['distribution'].items()))
                action=Retention.decide(a['distribution'],a['confirmed'],minimum=threshold)
                assert action.task==live.suggest(i+1,minimum=threshold).task
                if row['confirmed'][i] is not None:
                    assert row['confirmed'][i]==true
                    live.confirm(i+1,chosen=true)
                selected={k:a['choices'][k] for k in ('all','ask_once','post_count','belief','always_ask','ask_all')}
                selected['selected']=action.task
                out.append(dict(cluster=y['cluster'],truth=true,choices=selected,day=i,changed=y['changed_again'],
                                quality=y['quality'],adopted=y['adopted'],density=y['observed']))
    assert dif<1e-12
    decisions=OUT/'decisions.gz'
    if not decisions.exists():
        with gzip.open(decisions,'xt') as f:
            for row in out:
                f.write(json.dumps(row,separators=(',',':'))+'\n')
    policies=list(out[0]['choices'])
    summary=compare_choices(out,policies,main='selected')
    split={}
    for key,pick in [('all',lambda r:True),('quiet',lambda r:r['quality']>=.9),
                     ('noisy',lambda r:r['quality']<.75),('adoption',lambda r:r['adopted']),
                     ('return',lambda r:not r['adopted']),('shift',lambda r:r['changed']),
                     ('stable',lambda r:not r['changed'])]:
        wrong={}
        asks={}
        counts={}
        for method in ['selected','ask_once','belief','all','post_count']:
            chosen=[r['choices'][method] for r in out]
            wrong[method]=np.asarray([int(c is not None and c!=r['truth']) for c,r in zip(chosen,out)])
            asks[method]=np.asarray([int(c is None) for c in chosen])
        mask=np.asarray([pick(row) for row in out])
        contrasts={}
        for other in ['ask_once','belief','all','post_count']:
            for metric,d in [('wrong',wrong),('ask',asks)]:
                contrasts[other+'_'+metric]=100.*(d['selected']-d[other])
        split[key]=dict(n=int(mask.sum()),delta_pp=compare(out,contrasts,mask))
    receipt(OUT/'summary.json',dict(n=len(out),done=now(),seconds=perf_counter()-t,code=sha(Path(__file__)),
             lock=LOCK,policy=POLICY,threshold=threshold,validation=summary,groups=split,remote=final,
             max_absolute_error=dif,all_local_decisions_match=True,decisions=sha(decisions),
             limits='Secondary operating point after opening the first 3000 profiles. New random draws '
               'from the same law. Compare wrong and ask rates against ask_once. For wrong/ask price 5, '
               'the .80 posterior rule is the separate decision-cost comparator.'))
    for k,v in summary['methods'].items():
        print(k,v['wrong'],v['ask'],round(v['cost'],4))
    print(split['all']['delta_pp']['ask_once_wrong'],split['all']['delta_pp']['ask_once_ask'])


if __name__=='__main__':
    assert __debug__
    main()
