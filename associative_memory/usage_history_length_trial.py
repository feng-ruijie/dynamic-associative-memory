"""Replay more support events to test whether usage needs a longer history."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .cli import read_json, write_json
from .config import Config
from .model_cache import ROOT, SemanticEncoder
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_function_trial import arm_measurements
from .usage_gate_replay import OfflineEmbeddingCache
from .usage_report import metrics, paired
from .usage_study import GRAPHS


STEPS = (0,1,2,4,8,16)


def evaluate(run, graph, config, traces, original):
    cache = OfflineEmbeddingCache(config.embedding_digest)
    encoder = SemanticEncoder(cache)
    queries = defaultdict(dict)
    for row in original:
        if row['graph']==graph and row['method'] in ('static','dynamic'):
            queries[(row['scenario'],row['order'],row['id'])][row['method']] = row
    groups = defaultdict(list)
    for (namespace,order,_),arms in queries.items():
        groups[namespace,order].append(arms)
    path = run/(graph+'.sqlite')
    checksum = digest(path)
    rows = []
    with Store(path) as source, Store(':memory:') as store:
        source.conn.backup(store.conn)
        engine = Retriever(store,encoder,config)
        for (ns,order),cases in groups.items():
            stem = f'{ns}-{order}-'
            rid = stem+'history-length'
            history = [e['question'] for e in traces[graph][stem]['events']]
            if len(history)!=4:
                raise ValueError('The original four support prompts changed')
            store.create_run(rid,ns,'dynamic',config.to_dict())
            notes = {n['memory_id']:n['source_ids'] for n in store.list_nodes(ns)}
            for step in range(max(STEPS)+1):
                if step in STEPS:
                    before = store.state_hash(ns,rid)
                    edges = store.list_usage_edges(rid)
                    intensity = max((e['weight'] for e in edges),default=0.0)
                    for case in cases:
                        older = case['dynamic']
                        actual = engine.retrieve(rid,older['question'])
                        expected = case['static'] if step==0 else (older if step==4 else None)
                        if expected and actual['context']!=expected['context']:
                            raise ValueError(f'Historical control failed to reproduce at step {step}')
                        measured = arm_measurements(older,actual,notes)
                        rows.append(dict(**measured,graph=graph,method='static' if step==0 else 'dynamic',
                                         feedback_events=step,edge_count=len(edges),max_edge_weight=intensity))
                    if store.state_hash(ns,rid)!=before:
                        raise ValueError('A held-out query altered the usage trace')
                if step==max(STEPS):
                    break
                # The remaining events cycle the same four historical support requests.
                q = history[step%len(history)]
                retrieved = engine.retrieve(rid,q)
                store.record_event(rid,dict(retrieved,phase='support',event_id=f'event-{step}'))
    if digest(path)!=checksum or any(not trade['cached'] for trade in cache.log):
        raise ValueError('Trial mutated the original database or made an inference request')
    return rows


def summarize(rows):
    summaries = {}
    for split in ('dev','test'):
        eligible = [r for r in rows if r['split']==split]
        baseline = [r for r in eligible if not r['feedback_events']]
        summaries[split] = {}
        for step in STEPS:
            cases = [r for r in eligible if r['feedback_events']==step]
            summaries[split][str(step)] = dict(**metrics(cases), edges=mean(r['edge_count'] for r in cases),
                                              max_usage_weight=mean(r['max_edge_weight'] for r in cases),
                                              against_static=paired(baseline+cases) if step else None)
    return summaries


def experiment(run, output):
    manifest = read_json(run/'summary.json')['files']
    for name in ('protocol.json','supports.json','retrieval.json'):
        if digest(run/name)!=manifest[name]:
            raise ValueError(f'The original input changed: {name}')
    config = Config(**read_json(run/'protocol.json')['configuration'])
    supports,original = read_json(run/'supports.json'),read_json(run/'retrieval.json')
    tables, rows = {}, []
    for graph in GRAPHS:
        current = evaluate(run,graph,config,supports,original)
        rows.extend(current)
        tables[graph]=summarize(current)
        print(graph,{step:(round(v['recall'],2),round(v['max_usage_weight'],2))
                     for step,v in tables[graph]['test'].items()},flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,dict(inputs=manifest,method_sha256=digest(Path(__file__)),steps=STEPS,model_requests=0,
                           scope='The first four support events are the recorded history. Later checkpoints repeat '
                                 'those same four requests, without adding facts or answering the evaluation items.',
                           summary=tables,cases=rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/usage_final/paired')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.run,args.output)
