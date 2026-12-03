"""Test alternative weights on frozen historical usage edges."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from .cli import read_json, write_json
from .config import Config
from .model_cache import ROOT, SemanticEncoder
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache
from .usage_report import metrics, paired
from .usage_study import FrozenEdges, GRAPHS


MIN_COSELECTIONS = 2


def conditioned_weights(encoder, question, events, edges):
    """Scale each pair by its strongest match to a request that selected it."""
    query = encoder.encode(question)
    relevance = defaultdict(float)
    for event in events:
        score = max(0.0,min(1.0,float(query @ encoder.encode(event['question']))))
        for pair in combinations(sorted(event['selected']['dynamic']),2):
            relevance[pair] = max(relevance[pair],score)
    weighted = [dict(e,weight=e['weight']*relevance[e['node_lo'],e['node_hi']]) for e in edges]
    total = sum(e['weight'] for e in edges)
    scale = sum(e['weight'] for e in weighted)/total if total else 0.0
    flat = [dict(e,weight=e['weight']*scale) for e in edges]
    return {'query_conditioned':weighted,'uniform_attenuation':flat}


def replay(run, output, contextual=False):
    files = read_json(run/'summary.json')['files']
    for name in ('protocol.json','retrieval.json','supports.json'):
        if digest(run/name)!=files[name]:
            raise ValueError(f'Frozen input changed: {name}')
    config = Config(**read_json(run/'protocol.json')['configuration'])
    traces = read_json(run/'supports.json')
    old = defaultdict(dict)
    for row in read_json(run/'retrieval.json'):
        if row['method'] in ('static','dynamic'):
            old[(row['graph'],row['scenario'],row['order'],row['id'])][row['method']] = row

    cache = OfflineEmbeddingCache(config.embedding_digest)
    encoder = SemanticEncoder(cache)
    outcomes = []
    coverage = {}
    for graph in GRAPHS:
        with Store(run/(graph+'.sqlite')) as db:
            trace = traces[graph]
            original_edges = sum(len(item['edges']) for item in trace.values())
            kept_edges = sum(e['coactivation_count']>=MIN_COSELECTIONS
                             for item in trace.values() for e in item['edges'])
            coverage[graph] = dict(original_edges=original_edges, kept_edges=kept_edges)
            native = Retriever(db,encoder,config)
            for (g,namespace,order,_), methods in old.items():
                if g!=graph:
                    continue
                static,dynamic = methods['static'],methods['dynamic']
                stem = f'{namespace}-{order}-'
                rid = stem+'dynamic'
                before = db.state_hash(namespace,rid)
                question = dynamic['question']
                edges = db.list_usage_edges(rid)
                if edges!=trace[stem]['edges']:
                    raise ValueError('Saved usage graph differs from original early requests')
                previous = native.retrieve(rid,question)
                if previous['context']!=dynamic['context'] or previous['ranked']!=dynamic['ranked']:
                    raise ValueError('Original dynamic output did not reproduce')
                if contextual:
                    variants = conditioned_weights(encoder,question,trace[stem]['events'],edges)
                else:
                    variants = {'corroborated':[e for e in edges if e['coactivation_count']>=MIN_COSELECTIONS]}
                for method, alternative in variants.items():
                    results = Retriever(FrozenEdges(db,rid,alternative),encoder,config).retrieve(rid,question)
                    if not any(e['weight'] for e in alternative) and results['context']!=static['context']:
                        raise ValueError('Empty usage graph must reproduce static context')
                    gold = set(dynamic['gold_sources'])
                    found = gold.intersection(results['source_ids'])
                    keys = ('graph','scenario','order','id','split','condition','question','gold_sources')
                    outcomes.append(dict(**{k:dynamic[k] for k in keys},method=method,
                                         source_ids=results['source_ids'],selected_ids=results['selected_ids'],
                                         source_recall=len(found)/len(gold),complete=int(found==gold),
                                         original_edges=len(edges), retained_edges=len(alternative),
                                         original_weight=sum(e['weight'] for e in edges),
                                         effective_weight=sum(e['weight'] for e in alternative)))
                if db.state_hash(namespace,rid)!=before:
                    raise ValueError('Frozen retrieval changed history')

    original = [row for alternatives in old.values() for row in alternatives.values()]
    alternatives = ('query_conditioned','uniform_attenuation') if contextual else ('corroborated',)
    report = dict(retrospective=True, model_requests=0, cached_vectors=len(cache.log), input_hashes=files)
    if contextual:
        report['methods'] = dict(query_conditioned='Scale each usage edge by its highest cosine with an associated past request.',
                                 uniform_attenuation='Scale all edges equally, keeping the same total effective weight for each query.')
    else:
        report.update(minimum_coselections=MIN_COSELECTIONS,edge_coverage=coverage)
    for graph in GRAPHS:
        report[graph]={}
        for split in ('dev','test'):
            subset = [r for r in original+outcomes if r['graph']==graph and r['split']==split]
            groups = {method:[r for r in subset if r['method']==method]
                      for method in ('static','dynamic',*alternatives)}
            comparisons = {method:paired(groups['static']+[dict(r,method='dynamic') for r in groups[method]])
                           for method in ('dynamic',*alternatives)}
            report[graph][split]=dict(methods={k:metrics(v) for k,v in groups.items()},paired=comparisons)
            print(graph,split,*(f'{k} {v["delta"]:+.2f} pp' for k,v in comparisons.items()),flush=True)
    report['cases']=outcomes
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,report)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/usage_final/paired')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--contextual',action='store_true')
    args=parser.parse_args()
    replay(args.run,args.output,args.contextual)
