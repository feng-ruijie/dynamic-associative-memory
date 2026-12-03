"""Vary the number of support memories allowed to reinforce usage edges."""
import argparse
from collections import defaultdict
from dataclasses import replace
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
from .usage_study import FrozenEdges, GRAPHS


CAPS = (1,2,3,4)


def evaluate(run, graph, config, traces, original):
    cache = OfflineEmbeddingCache(config.embedding_digest)
    encoder = SemanticEncoder(cache)
    groups = defaultdict(dict)
    for row in original:
        if row['graph']==graph and row['method'] in ('static','dynamic'):
            groups[(row['scenario'],row['order'])].setdefault(row['id'],{})[row['method']] = row
    path = run/(graph+'.sqlite')
    checksum = digest(path)
    rows = []
    with Store(path) as source, Store(':memory:') as store:
        source.conn.backup(store.conn)
        for (ns,order),queries in groups.items():
            stem = f'{ns}-{order}-'
            events = traces[graph][stem]['events']
            notes = {n['memory_id']:n['source_ids'] for n in store.list_nodes(ns)}
            evaluation = stem+'feedback-test'
            store.create_run(evaluation,ns,'dynamic',config.to_dict())
            for cap in CAPS:
                support_config = replace(config,max_selected_nodes=cap)
                rid = stem+f'feedback-{cap}'
                store.create_run(rid,ns,'dynamic',support_config.to_dict())
                support_engine = Retriever(store,encoder,support_config)
                observed_sizes = []
                for i,event in enumerate(events):
                    result = support_engine.retrieve(rid,event['question'])
                    if cap==config.max_selected_nodes and result['selected_ids']!=event['selected']['dynamic']:
                        raise ValueError('The original support selections did not reproduce')
                    observed_sizes.append(len(result['selected_ids']))
                    store.record_event(rid,dict(result,phase='support',event_id=f'memory-{i}'))
                edges = store.list_usage_edges(rid)
                engine = Retriever(FrozenEdges(store,evaluation,edges),encoder,config)
                frozen = store.state_hash(ns,evaluation)
                for reference in queries.values():
                    previous = reference['dynamic']
                    retrieved = engine.retrieve(evaluation,previous['question'])
                    control = reference['static'] if cap==1 else previous if cap==config.max_selected_nodes else None
                    if control and retrieved['context']!=control['context']:
                        raise ValueError('A feedback control did not reproduce')
                    rows.append(dict(**arm_measurements(previous,retrieved,notes),graph=graph,support_cap=cap,
                                     method='static' if cap==1 else 'dynamic',
                                     mean_support_size=mean(observed_sizes),edges=len(edges)))
                if store.state_hash(ns,evaluation)!=frozen:
                    raise ValueError('Evaluation altered the history')
    if digest(path)!=checksum or any(not request['cached'] for request in cache.log):
        raise ValueError('Trial mutated the original snapshot or used inference')
    return rows


def summarize(rows):
    out = {}
    for split in ('dev','test'):
        eligible = [r for r in rows if r['split']==split]
        control = [r for r in eligible if r['support_cap']==1]
        out[split] = {}
        for cap in CAPS:
            selected = [r for r in eligible if r['support_cap']==cap]
            out[split][str(cap)] = dict(**metrics(selected),edges=mean(r['edges'] for r in selected),
                                        mean_support_size=mean(r['mean_support_size'] for r in selected),
                                        against_no_history=paired(control+selected) if cap>1 else None)
    return out


def experiment(run, out):
    hashes = read_json(run/'summary.json')['files']
    for fname in ('protocol.json','supports.json','retrieval.json'):
        if digest(run/fname)!=hashes[fname]:
            raise ValueError(f'Frozen input changed: {fname}')
    config = Config(**read_json(run/'protocol.json')['configuration'])
    if config.max_selected_nodes!=3:
        raise ValueError('The experiment requires the original three-note retrieval control')
    supports,original = read_json(run/'supports.json'),read_json(run/'retrieval.json')
    tables, rows = {}, []
    for graph in GRAPHS:
        cases = evaluate(run,graph,config,supports,original)
        rows.extend(cases)
        tables[graph]=summarize(cases)
        print(graph,{cap:(round(v['recall'],2),round(v['edges'],2))
                     for cap,v in tables[graph]['test'].items()},flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    write_json(out,dict(inputs=hashes,code_sha256=digest(Path(__file__)),support_caps=CAPS,
                        test_cap=3,model_requests=0,
                        scope='Four original support messages in each recorded order. The cap changes only while '
                              'learning usage edges from support. Every evaluation query keeps the original three-note limit.',
                        tables=tables,cases=rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/usage_final/paired')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.run,args.output)
