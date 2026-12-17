"""Compare identical first-clarification requirements, including post-expiry-only controls."""
from collections import Counter
from itertools import groupby
from pathlib import Path
from time import perf_counter
import numpy as np
from .feedback import OUT,read,sha,now
from scripts.return_study.paths import receipt,save
from scripts.return_study.score import compare


def post_methods(observed):
    if not observed:
        return dict(first=None,last=None,post_count=None,post_decay=None)
    total=Counter(observed)
    rec=Counter()
    for j,item in enumerate(reversed(observed)):
        rec[item]+=.8**j
    def winner(counts):
        top=counts.most_common(2)
        return top[0][0] if len(top)==1 or top[0][1]>top[1][1]+1e-9 else None
    return dict(first=observed[0],last=observed[-1],post_count=winner(total),post_decay=winner(rec))


def compare_choices(rows,policies,main='ask_once'):
    summary,losses={},{}
    for key in policies:
        true=np.asarray([r['truth']==r['choices'][key] for r in rows])
        ask=np.asarray([r['choices'][key] is None for r in rows])
        wrong=~(true|ask)
        costs=5*wrong.astype(float)+ask
        losses[key]=costs
        summary[key]=dict(n=len(rows),right=int(true.sum()),wrong=int(wrong.sum()),ask=int(ask.sum()),
               cost=float(costs.mean()),coverage=float((~ask).mean()),
               precision=float(true.sum()/(~ask).sum()) if (~ask).any() else None)
    ci=compare(rows,{k:losses[main]-v for k,v in losses.items() if k!=main},np.ones(len(rows),bool))
    return dict(methods=summary,paired_cost=ci)


def run():
    start=perf_counter()
    report=read(OUT/'report.json')
    assert report['health']['correct']==report['health']['writes'] and sha(OUT/'scored.json')==report['scores']
    samples=read(OUT/'scored.json')
    checks=[]
    for (_,adopt),group in groupby(samples,key=lambda r:(r['cluster'],r['adoption'])):
        prior=[]
        for sample in group:
            p=sample['predictions']
            choices=post_methods(prior)
            choices['ask_all']=p['all']['item'] if prior else None
            choices['ask_once']=p['ask_once']['item']
            choices['ask_quarantine']=p['ask_quarantine']['item']
            checks.append(dict(cluster=sample['cluster'],adopt=adopt,truth=sample['truth'],
                               offset=sample['index'],choices=choices))
            if sample['will_observe']:
                prior.append(sample['truth'])
    save(OUT/'post.json',checks)
    result=compare_choices(checks,list(checks[0]['choices']))
    receipt(OUT/'post.report.json',dict(done=now(),seconds=perf_counter()-start,source=report['scores'],
           code=sha(Path(__file__)),output=sha(OUT/'post.json'),result=result,
           notice='Post-hoc same-history alternative rules. All require information after the trial. '
           'The very first post-trial choice in the paired generator is noise-free if it is observed. '
           'These are selective policies, not first-question accuracy. No additional generation.'))
    for key,value in result['methods'].items():
        print(key,value['right'],value['wrong'],value['ask'],round(value['cost'],4))


if __name__=='__main__':
    run()
