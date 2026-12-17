"""Post-hoc matched daily exposure for all simple paths; retrieval-only controls."""
from collections import Counter
from pathlib import Path
from time import perf_counter
from .fit import RUN,now,read,sha,save,receipt,DAY
from .paths import OUT,mp,ROLES
from scripts.return_study.grade import compare

DEST = RUN/'path-matched'
DEST.mkdir(exist_ok=True)


def capped(stream):
    seen = set()
    for item in stream:
        k = (item.tick//DAY,item.source,item.destination)
        if k not in seen:
            seen.add(k)
            yield item


def discount(history,focus,layers,rate):
    """Exact enumeration on the small typed catalog, independent of the production decoder."""
    active = [(1.,focus,())]
    for targets in layers.values():
        following = []
        for probability,source,trail in active:
            mass = Counter()
            selected = [e for e in history if e.source==source and e.destination in targets]
            for i,e in enumerate(reversed(selected)):
                mass[e.destination] += rate**i
            norm = sum(mass.values())
            for key,m in mass.items():
                following.append((probability*(m/norm),key,(*trail,key)))
        active = following
    if not active:
        raise AssertionError('No complete path')
    return min(active,key=lambda x:(-x[0],x[2]))[2]


def main():
    t = perf_counter()
    inputs,forecasts,labels = [read(OUT/name) for name in ('input.json','forecasts.json','labels.json')]
    rows = []
    for x,actual,truth in zip(inputs,forecasts,labels,strict=True):
        assert x['key']==actual['key']==truth['key']
        stream = [mp.Use(**e) for e in x['history']]
        daily = list(capped(stream))
        catalog = x['inputs']['pool']
        chosen = {name:tuple(arm['selected'][k] for k in ROLES) for name,arm in actual['results'].items()}
        for rule in ('last','count','decay','adaptive'):
            path = mp.retrieve(x['start'],catalog,daily,before=x['cutoff'],rule=rule)
            chosen[rule+'_daily'] = path.items
        assert chosen['adaptive']==chosen['adaptive_daily']
        for factor in (.5,.6,.7,.8,.9,1.):
            chosen['retention_'+str(factor)] = discount(daily,x['start'],catalog,factor)
        assert chosen['retention_0.8']==chosen['decay_daily']
        assert chosen['retention_1.0']==chosen['count_daily']
        rows.append(dict(key=x['key'],before=len(stream),after=len(daily),chosen=chosen))
    target = DEST/'paths.json'
    save(target,rows)
    details = {}
    for case in ('all','except_retry',*read(OUT/'setup.json')['scenarios']):
        subset = [(r,y) for r,y in zip(rows,labels) if case=='all' or case==y['scenario']
                  or (case=='except_retry' and y['scenario']!='retry')]
        hits = {k:[tuple(y['ids'][s] for s in ROLES)==r['chosen'][k] for r,y in subset]
                for k in rows[0]['chosen']}
        panel = dict(n=len(subset),correct={k:sum(v) for k,v in hits.items()})
        if case in ('all','except_retry'):
            panel['paired_pp'] = {k:compare(hits['adaptive'],v,[r for _,r in subset]) for k,v in hits.items()}
        details[case]=panel
        print(case,panel['n'],*(panel['correct'][k] for k in ['adaptive','count_daily','decay','decay_daily',
                'retention_0.5','retention_0.6','retention_0.7','retention_0.9']))
    receipt(DEST/'summary.json',dict(done=now(),seconds=perf_counter()-t,script=sha(Path(__file__)),
            score=sha(OUT/'results.json'),output=sha(target),results=details,api_cny=0,input_tokens=0,output_tokens=0,
            current_rule='One vote per confirmed source-destination pair per day. All queries retained. '
            'Same path search and card budget. Independent enumeration cross-check at retention .8 and 1.',
            limitation='Post-hoc retrieval-only check motivated by the retry stratum. No new reader output, '
            'no use of the best retention as a prespecified baseline.'))


if __name__=='__main__':
    main()
