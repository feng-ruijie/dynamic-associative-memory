"""Measure how much usage scoring matters with the candidate pools held fixed."""
import argparse
from dataclasses import replace
from pathlib import Path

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


STRENGTHS = (0.0,0.125,0.25,0.5,1.0)


def name(beta):
    return f'beta_{beta:g}'


def evaluate(run, original, graph, traces, rows):
    path = run/(graph+'.sqlite')
    checksum = digest(path)
    cache = OfflineEmbeddingCache(original.embedding_digest)
    encoder = SemanticEncoder(cache)
    results = []
    with Store(path) as source, Store(':memory:') as trial:
        source.conn.backup(trial.conn)
        notes_by_namespace = {}
        for row in rows:
            if row['graph']!=graph or row['method']!='dynamic':
                continue
            namespace,order = row['scenario'],row['order']
            stem = f'{namespace}-{order}-'
            edges = traces[graph][stem]['edges']
            if namespace not in notes_by_namespace:
                notes_by_namespace[namespace] = {n['memory_id']:n['source_ids'] for n in trial.list_nodes(namespace)}
            notes = notes_by_namespace[namespace]
            static_id = stem+'strength-static'
            trial.create_run(static_id,namespace,'static',original.to_dict())
            baseline = Retriever(trial,encoder,original).retrieve(static_id,row['question'])
            results.append(dict(**arm_measurements(row,baseline,notes),graph=graph,method='static'))
            for beta in STRENGTHS:
                cfg = replace(original,beta_usage=beta)
                rid = stem+'strength-'+name(beta)
                trial.create_run(rid,namespace,'dynamic',cfg.to_dict())
                view = FrozenEdges(trial,rid,edges)
                ranked = Retriever(view,encoder,cfg).retrieve(rid,row['question'])
                if ranked['candidate_ids']!=row['candidate_ids']:
                    raise ValueError('The usage strength changed the fixed pool')
                if beta==original.beta_usage and ranked['context']!=row['context']:
                    raise ValueError('The original usage weight did not reproduce')
                results.append(dict(**arm_measurements(row,ranked,notes),graph=graph,method=name(beta)))
    if digest(path)!=checksum or any(not call['cached'] for call in cache.log):
        raise ValueError('The trial changed frozen inputs or made a model request')
    return results


def summarize(rows):
    methods = ['static',*[name(beta) for beta in STRENGTHS]]
    tables = {}
    for split in ('dev','test'):
        study = [r for r in rows if r['split']==split]
        controls = [r for r in study if r['method']=='static']
        tables[split] = {}
        for method in methods:
            data = [r for r in study if r['method']==method]
            tables[split][method]=metrics(data)
            if method!='static':
                tables[split][method]['vs_static']=paired(controls+[dict(r,method='dynamic') for r in data])
    # Earlier entries are simpler controls and win exact ties.
    selected = max(methods,key=lambda method:tables['dev'][method]['recall'])
    return dict(selected_on_development=selected,summary=tables)


def experiment(run, out):
    hashes = read_json(run/'summary.json')['files']
    for fname in ('protocol.json','supports.json','retrieval.json'):
        if digest(run/fname)!=hashes[fname]:
            raise ValueError(f'The original experiment input changed: {fname}')
    config = Config(**read_json(run/'protocol.json')['configuration'])
    if config.beta_usage not in STRENGTHS:
        raise ValueError('The original weight must be an explicit control')
    traces = read_json(run/'supports.json')
    rows = read_json(run/'retrieval.json')
    tables, cases = {}, []
    for graph in GRAPHS:
        data = evaluate(run,config,graph,traces,rows)
        cases.extend(data)
        result = summarize(data)
        tables[graph]=result
        print(graph,result['selected_on_development'],{k:round(v['recall'],2)
              for k,v in result['summary']['test'].items()},flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    write_json(out,dict(input_hashes=hashes,code_sha256=digest(Path(__file__)),weights=STRENGTHS,model_requests=0,
                        scope='Original 24-scenario corpus and support schedules. '
                              'Only usage scoring strength varies across the dynamic runs.',
                        settings=config.to_dict(),tables=tables,cases=cases))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/usage_final/paired')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.run,args.output)
