"""Matched policy loss and first-response uncertainty in independently generated follow-ups."""
import json,gzip
from time import perf_counter
from pathlib import Path
import numpy as np
from .noise import OUT,read,sha,now
from .noise_run import forecast
from .postcontrols import compare_choices
from scripts.return_study.paths import receipt

LOCK='d868193c3f15886e41cac63c8ec917ca690a1cc0c92f50b642cab28ea5204c7c'


def main():
    start=perf_counter()
    config=read(OUT/'lock.json')
    done=read(OUT/'done.json')
    assert sha(OUT/'lock.json')==LOCK==done['lock'] and (OUT/'run.exit').read_text().strip()=='0'
    assert sha(OUT/'results.gz')==done['output'] and sha(OUT/'labels.json')==config['labels']
    assert sha(OUT/'streams.gz')==config['files']['streams.gz']
    rows=[]
    max_error=0.
    with gzip.open(OUT/'streams.gz','rt') as inputs,gzip.open(OUT/'results.gz','rt') as remote:
        for a,b,label in zip(inputs,remote,read(OUT/'labels.json'),strict=True):
            record=json.loads(a)
            observed=json.loads(b)
            local=forecast(record,config['params'])
            assert observed['id']==label['id']==local['id']
            for i,(u,v,truth) in enumerate(zip(observed['answers'],local['answers'],label['actual'],strict=True)):
                assert u['choices']==v['choices'] and u['confirmed']==v['confirmed']
                max_error=max(max_error,max(abs(p-v['distribution'][k]) for k,p in u['distribution'].items()))
                assert record['confirmed'][i] is None or record['confirmed'][i]==truth
                rows.append(dict(cluster=label['cluster'],day=i,truth=truth,adopted=label['adopted'],
                     quality=label['quality'],drift=label['changed_again'],observed=label['observed'],
                     choices=u['choices'],confirmed=u['confirmed']))
    assert max_error<1e-12
    methods=list(rows[0]['choices'])
    results={}
    for name,keep in dict(all=lambda r:True,first=lambda r:r['day']==0,new_evidence=lambda r:r['confirmed']>0,
           adopted=lambda r:r['adopted'],reverted=lambda r:not r['adopted'],shift=lambda r:r['drift'],
           stable=lambda r:not r['drift'],low_noise=lambda r:r['quality']>=.9,high_noise=lambda r:r['quality']<.75,
           limited=lambda r:r['observed']==.5).items():
        panel=compare_choices([r for r in rows if keep(r)],methods)
        results[name]=panel
        print(name,*(round(panel['methods'][k]['cost'],3) for k in ('all','ask_all','ask_once','post_count','belief')))
    receipt(OUT/'summary.json',dict(registered=LOCK,done=now(),seconds=perf_counter()-start,n=len(rows),
        results=results,script=sha(Path(__file__)),matches=True,max_error=max_error,remote=done,
        direction='Differences are ask_once minus the named method. Negative favors ask_once. '
           'Noisy first confirmations, true calendar supplied, no LLM.'))


if __name__=='__main__':
    assert __debug__
    main()
