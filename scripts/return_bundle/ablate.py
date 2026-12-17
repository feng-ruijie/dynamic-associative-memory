"""Post-score, retrieval-only checks on the bundle worlds; no additional reader calls."""
from collections import Counter,defaultdict
from dataclasses import replace
from random import Random
from pathlib import Path
from time import perf_counter
from .build import RUN, mb, ROLES, read, sha, save, now, DAY
from .fit import receipt
from scripts.return_study.grade import compare
from associative_memory import episode_change as ec

OUT = RUN/'controls'
OUT.mkdir(exist_ok=True)
PARENT = RUN/'operator'


def predict(case,baseline):
    events = [mb.Activation(**e) for e in case['history']]
    info = case['inputs']
    q,pool = info['q'],info['pool']
    pairs = [e for e in events if (not q['view'] or e.view==q['view']) and e.context==q['context']]
    days = sorted({e.tick//DAY for e in events})
    seed = int(case['key'],16)
    order = list(days[:-1])
    Random(seed+300).shuffle(order)
    remap = dict(zip(days,[*order,days[-1]]))
    moved = sorted([replace(e,tick=remap[e.tick//DAY]*DAY+e.tick%DAY) for e in events],key=lambda e:e.tick)
    assert Counter((e.view,e.context,tuple(e.used.items())) for e in events)==Counter(
        (e.view,e.context,tuple(e.used.items())) for e in moved)
    assert [e for e in events if e.tick//DAY==days[-1]]==[e for e in moved if e.tick//DAY==days[-1]]
    policy = mb.settings()
    def ask(stream=events,**changes):
        result = mb.recall(pool,stream,**q,options={**policy,**changes})
        return {k:result.selected.get(k,stream[-1].used[k]) for k in ROLES}
    original = ask()
    assert original==baseline['retrieved']['local']
    results = dict(local=original,static=ask(drift=0.),global_matched=ask(local=0.),raw_uses=ask(collapse=False),
                   no_joint=ask(use_joint=False),past_order_rewired=ask(moved),transient={},
                   joint=baseline['retrieved']['joint'],first=baseline['retrieved']['first_pair'],
                   last=baseline['retrieved']['latest_pair'],single=baseline['retrieved']['best_single'])
    for role in ROLES:
        observations = [dict(time=e.tick,id=e.receipt,view=e.view,context=e.context,task=e.used[role]) for e in events]
        pred = ec.infer(pool[role],observations,q['view'],q['context'])
        results['transient'][role] = max(pred.masses,key=pred.masses.get) if pred.masses else events[-1].used[role]
        distinct = {}
        for e in pairs:
            distinct[e.tick//DAY,e.used[role]] = e
        for decay in (1.,.9,.7,.5):
            mass = Counter()
            for (day,item),e in distinct.items():
                mass[item] += decay**(days[-1]-day)
            winner = next((e.used[role] for e in reversed(pairs) if mass[e.used[role]]==max(mass.values())),
                          events[-1].used[role])
            results.setdefault(f'joint_day_{decay}',{})[role] = winner
    return results


def main():
    t = perf_counter()
    inputs,labels,baseline = [read(PARENT/f) for f in ('input.json','labels.json','forecasts.json')]
    outputs = []
    for item,previous in zip(inputs,baseline,strict=True):
        assert item['key']==previous['key']
        outputs.append(dict(key=item['key'],picks=predict(item,previous)))
    save(OUT/'retrieved.json',outputs)
    measures = {}
    for scenario in ['all',*read(PARENT/'setup.json')['scenarios']]:
        picked = [(a,b) for a,b in zip(labels,outputs,strict=True) if scenario=='all' or a['scenario']==scenario]
        scores = {key:[v['picks'][key]==r['ids'] for r,v in picked] for key in outputs[0]['picks']}
        counts = {k:sum(v) for k,v in scores.items()}
        measures[scenario] = dict(n=len(picked),hits=counts)
        if scenario=='all':
            measures[scenario]['differences'] = {key:compare(scores['local'],values,[r for r,_ in picked])
                                                  for key,values in scores.items() if key!='local'}
            print(counts)
    receipt(OUT/'ablation.json',dict(done=now(),seconds=perf_counter()-t,
            note='Post-hoc, same questions, fixed retrieval only. Global matched uses the same priors as local. '
                 'Age weighting is per calendar day and same-day use of the same role is capped. '
                 'Order intervention preserves final day and all co-occurrence counts. No reader calls.',
            source=sha(PARENT/'results.json'),script=sha(Path(__file__)),output=sha(OUT/'retrieved.json'),
            token_in=0,token_out=0,api_cny=0,measures=measures))


if __name__=='__main__':
    assert __debug__
    main()
