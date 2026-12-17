"""Seal the development decision and inputs before any held-out scoring."""
from datetime import datetime
from pathlib import Path
from .freeze import ROOT,RUN,save,sha
from .encode import read


def lock():
    first=read(RUN/'dev-ranking-v1.json')
    alt=read(RUN/'dev-ranking-v2.json')
    assert first['core']==sha(ROOT/'associative_memory/workflow_rank.py')
    assert alt['engine']==sha(ROOT/'associative_memory/workflow_route.py')
    results={k:v['score'] for k,v in first['config'].items()}
    results.update({'route_'+k:v['correct'] for k,v in alt['development'].items()})
    assert results['content']==max(results[k] for k in ['content','frequency','route_content'])
    assert results['dynamic']>=results['route_linked']
    model=dict(params=first['config'],routed=alt['parameters'],seeds=list(range(50)))
    save(RUN/'params.json',model)
    paths={k:RUN/k for k in ['data.json','params.json','hold.inputs.json','hold.sim.json','hold.build.json']}
    for p in [ROOT/'associative_memory/workflow_rank.py',ROOT/'associative_memory/workflow_route.py',
              Path(__file__).with_name('predict.py')]:
        paths[p.name]=p
    record=dict(registered=datetime.now().astimezone().isoformat(),form='Closed-set first tool after simulated interruption',
        n=455,clusters=337,metric='Exact top-1 over all rows. First function name of the actual later turn.',
        primary='dynamic vs content. Content includes nearest past use, schema, name, lexical and episode context. '
                'Do not substitute a weaker baseline or the best-performing test arm.',
        controls='Frequency, global counts, unaided cues, hierarchical variants, masked dynamic features and mean of '
                 '50 fixed link permutations. Single vs multiple prior task options and matching-name breakdown only.',
        bootstrap='10000 resamples with replacement of entire parent sessions; row-weighted mean. Seed 20261214.',
        development=results,dev={n:sha(RUN/n) for n in ['dev-ranking-v1.json','dev-ranking-v2.json']},
        files={n:sha(p) for n,p in paths.items()},
        limitations='Same BF16 feature cache and output roster throughout. No identifier or insertion position is used '
                    'as a feature. Artificial interruption; candidate set assumes prior use; not the public leaderboard. '
                    'Single user turns and multi-source log fragments vary in realism. No argument correctness claim.')
    if (RUN/'frozen.json').exists():
        record['registered']=read(RUN/'frozen.json')['registered']
    save(RUN/'frozen.json',record)
    print(results,sha(RUN/'frozen.json'))


if __name__=='__main__':
    lock()
