"""Post-score trace for all misses connected to a test seed. No parameter changes."""
from pathlib import Path
from time import perf_counter
import sys

import locomo_feedback as run


def inspect(out):
    start = perf_counter()
    fit = run.frozen(out)
    assert run.read(out/'results.json')['cases'] == run.digest(out/'cases.json')
    history = run.read(run.OLD/'history.json')
    eligible = [c for c in run.read(out/'cases.json') if any(t['seed'] for t in c['reach'].values())]
    traces = []
    for ns, idx in sorted({run.key(r) for r in eligible}):
        group = [r for r in eligible if run.key(r) == (ns,idx)]
        question = group[0]['question']
        saved = next(r for r in run.read(out/(ns+'.json'))['rows'] if r['index']==idx)
        edges = {**fit[ns]['edges'], **{k:history[ns]['edges'][k] for k in ('shown','cited')}}
        with run.trial.scenario(run.OLD,ns,'test') as (db,enc,cfg):
            notes = {n['memory_id']:n for n in db.list_nodes(ns)}
            raw = {s['interaction_id']:s for s in db.list_raw(ns)}
            scores, results = run.get_ranks(db,enc,cfg,ns,question,notes,raw,edges)
            targets = {s for r in group for s,f in r['reach'].items() if f['seed']}
            for name in ('bare','gold'):
                r = results[name]
                assert r['context_hash'] == saved['arms']['2000'][name]['context_hash']
                for sid in sorted(targets):
                    m = fit[ns]['source_map'][sid]
                    rank = next((i for i,v in enumerate(r['ranked'],1) if v['memory_id']==m),None)
                    info = r['ranked'][rank-1] if rank else {}
                    traces.append(dict(ns=ns,index=idx,method=name,source=sid,memory=m,
                        eligible_budgets=[g['budget'] for g in group if g['reach'].get(sid,{}).get('seed')],
                        hybrid=scores[m],candidate_rank=rank,score=info.get('score'),
                        final_size=len(r['selected_ids']), paths=info.get('paths',[]),
                        skip=next((x['reason'] for x in r['skipped'] if x['memory_id']==m),None)))
    return dict(posthoc=True,recorded=run.now(),seconds=perf_counter()-start,
                source=run.digest(out/'cases.json'),script=run.digest(Path(__file__)),
                model_calls=0, API_cny=0, rows=traces)


if __name__ == '__main__':
    folder=Path(sys.argv[1]).resolve()
    run.save(folder/'paths.json',inspect(folder))
