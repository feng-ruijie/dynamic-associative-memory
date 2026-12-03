"""Separate candidate expansion from score boosts in historical retrieval."""
import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean

from .cli import read_json, write_json
from .config import Config
from .model_cache import ROOT, SemanticEncoder
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache
from .usage_report import metrics, paired
from .usage_study import FrozenEdges, GRAPHS


DIRECT_CANDIDATES = (2, 4, 6)
ARMS = ('static','expand_only','boost_only','dynamic')


def arm_measurements(row, result, notes):
    gold = set(row['gold_sources'])
    selected = gold.intersection(result['source_ids'])
    candidate_sources = {sid for mid in result['candidate_ids'] for sid in notes[mid]}
    keys = ('id','scenario','order','split','condition','question','gold_sources')
    return dict(**{key:row[key] for key in keys},selected_ids=result['selected_ids'],
                source_ids=result['source_ids'],source_recall=len(selected)/len(gold),complete=int(selected==gold),
                candidate_count=len(result['candidate_ids']),candidate_recall=len(gold&candidate_sources)/len(gold),
                tokens=result['context_tokens'])


def evaluate(graph, run, traces, old, original):
    cache = OfflineEmbeddingCache(original.embedding_digest)
    encoder = SemanticEncoder(cache)
    answers = []
    path = run/(graph+'.sqlite')
    checksum = digest(path)
    with Store(path) as source, Store(':memory:') as trial:
        source.conn.backup(trial.conn)
        for direct_k in DIRECT_CANDIDATES:
            config = replace(original,direct_k=direct_k)
            unweighted = replace(config,beta_usage=0.0)
            for row in old:
                if row['graph']!=graph:
                    continue
                ns, order = row['scenario'], row['order']
                question = row['question']
                stem = f'{ns}-{order}-'
                prefix = stem+f'functional-{direct_k}-'
                edges = traces[graph][stem]['edges']
                for mode in ('static','dynamic','expand_only'):
                    trial.create_run(prefix+mode, ns, 'static' if mode=='static' else 'dynamic',
                                     (unweighted if mode=='expand_only' else config).to_dict())
                static = Retriever(trial,encoder,config).retrieve(prefix+'static',question)
                pool = set(static['candidate_ids'])
                in_pool = [edge for edge in edges if edge['node_lo'] in pool and edge['node_hi'] in pool]
                dynamic_id = prefix+'dynamic'
                expand_id = prefix+'expand_only'
                dynamic = Retriever(FrozenEdges(trial,dynamic_id,edges),encoder,config).retrieve(dynamic_id,question)
                boost = Retriever(FrozenEdges(trial,dynamic_id,in_pool),encoder,config).retrieve(dynamic_id,question)
                expand = Retriever(FrozenEdges(trial,expand_id,edges),encoder,unweighted).retrieve(expand_id,question)
                if set(boost['candidate_ids'])!=pool:
                    raise ValueError('Score-only arm changed the set of candidates')
                if expand['candidate_ids']!=dynamic['candidate_ids']:
                    raise ValueError('The scoring weight changed candidate expansion')
                if direct_k==original.direct_k and dynamic['context']!=row['context']:
                    raise ValueError('The original dynamic result did not reproduce')
                notes = {n['memory_id']:n['source_ids'] for n in trial.list_nodes(ns)}
                for method,result in [('static',static),('expand_only',expand),('boost_only',boost),('dynamic',dynamic)]:
                    measured = arm_measurements(row,result,notes)
                    answers.append(dict(**measured,method=method,graph=graph,direct_candidates=direct_k))
            print(graph,direct_k,'initial candidates evaluated',flush=True)
    if digest(path)!=checksum or any(not r['cached'] for r in cache.log):
        raise ValueError('The experiment mutated a frozen snapshot or made a model call')
    return answers


def experiment(run, output):
    hashes = read_json(run/'summary.json')['files']
    for name in ('protocol.json','supports.json','retrieval.json'):
        if digest(run/name)!=hashes[name]:
            raise ValueError(f'Input differs from the original trial: {name}')
    config = Config(**read_json(run/'protocol.json')['configuration'])
    traces = read_json(run/'supports.json')
    original = [r for r in read_json(run/'retrieval.json') if r['method']=='dynamic']
    cases = []
    tables = {}
    for graph in GRAPHS:
        outcomes = evaluate(graph,run,traces,original,config)
        cases.extend(outcomes)
        tables[graph] = {}
        for direct_k in DIRECT_CANDIDATES:
            tables[graph][str(direct_k)] = {}
            for split in ('dev','test'):
                selected = [r for r in outcomes if r['direct_candidates']==direct_k and r['split']==split]
                arms = {method:[r for r in selected if r['method']==method] for method in ARMS}
                tables[graph][str(direct_k)][split] = {
                    method:dict(**metrics(rows),candidate_recall=100*mean(r['candidate_recall'] for r in rows),
                                mean_candidates=mean(r['candidate_count'] for r in rows),
                                vs_static=paired(arms['static']+[dict(r,method='dynamic') for r in rows])
                                if method!='static' else None)
                    for method,rows in arms.items()
                }
            findings = tables[graph][str(direct_k)]['test']
            print(graph,direct_k,*(f'{m} {v["recall"]:.2f}%' for m,v in findings.items()),flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,dict(input_hashes=hashes,method_hash=digest(Path(__file__)),model_requests=0,
                           design='Replay identical frozen usage graphs. Vary direct pool size and whether usage affects '
                                  'candidate expansion, scores, both or neither. The original four support events are unchanged.',
                           static_profile=config.to_dict(),arms=list(ARMS),tables=tables,cases=cases))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/usage_final/paired')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.run,args.output)
