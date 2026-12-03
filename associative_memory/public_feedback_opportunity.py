"""Locate missing evidence along the learned-edge retrieval and packing stages."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .cli import read_json, write_json
from .config import Config
from .model_cache import ROOT, SemanticEncoder
from .public_usage_replay import ORDERS, fixtures
from .public_verified_feedback_trial import ARMS, train_pair
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache
from .usage_study import FrozenEdges


def audit(folder, ns, expected):
    snapshot = folder/'memory.sqlite'
    checksum = digest(snapshot)
    checks = {order:{arm:Counter() for arm in ARMS} for order in ORDERS}
    missing_rows = []
    with Store(snapshot) as source, Store(':memory:') as store:
        source.conn.backup(store.conn)
        base_id = ns+'__compact_paired'
        cfg = Config(**store.get_run(base_id)['config'])
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        static = Retriever(store,encoder,cfg)
        nodes = {n['memory_id']:n for n in store.list_nodes(ns)}
        raw = {r['interaction_id']:r for r in store.list_raw(ns)}
        evaluation = ns+'__opportunity_eval'
        store.create_run(evaluation,ns,'dynamic',cfg.to_dict())
        frozen = store.state_hash(ns,evaluation)
        for order in ORDERS:
            learned = train_pair(store,ns,cfg,nodes,raw,expected['support'],order)
            for arm,edges in learned.items():
                connections = defaultdict(set)
                for edge in edges:
                    if edge['weight']>0:
                        a,b = edge['node_lo'],edge['node_hi']
                        connections[a].add(b)
                        connections[b].add(a)
                exposed = {sid for mid in connections for sid in nodes[mid]['source_ids']}
                dynamic = Retriever(FrozenEdges(store,evaluation,edges),encoder,cfg)
                stats = checks[order][arm]
                for row in expected['cases']:
                    if not row['gold']:
                        continue
                    base = static.retrieve(base_id,row['question'])
                    result = dynamic.retrieve(evaluation,row['question'])
                    if (base['source_ids']!=row['static']['sources']
                            or result['source_ids']!=row['retrieved'][order][arm]['sources']):
                        raise ValueError('The previously scored context did not reproduce')
                    seed_neighbors = {v for seed in result['seeds'] for v in connections[seed]}
                    connected = {sid for mid in seed_neighbors for sid in nodes[mid]['source_ids']}
                    usage_candidates = {sid for n in result['ranked']
                                        if any(p['kind']=='usage' for p in n['paths'])
                                        for sid in nodes[n['memory_id']]['source_ids']}
                    gold = set(row['gold'])
                    missed = gold - set(base['source_ids'])
                    regained = set(result['source_ids']) & missed
                    stats['questions'] += 1
                    stats['missing_source_instances'] += len(missed)
                    stats['recovered'] += len(regained)
                    stats['previous_evidence_lost'] += len(gold & (set(base['source_ids'])-set(result['source_ids'])))
                    if missed:
                        stats['questions_with_missing_evidence'] += 1
                        stats['missing_sources_on_any_learned_edge'] += len(missed&exposed)
                        stats['missing_sources_linked_to_a_seed'] += len(missed&connected)
                        stats['missing_sources_in_usage_candidates'] += len(missed&usage_candidates)
                        stats['recovered_via_usage_candidate'] += len(regained&usage_candidates)
                        for sid in sorted(missed):
                            missing_rows.append(dict(index=row['index'],order=order,arm=arm,source=sid,
                                on_edge=sid in exposed,linked_to_seed=sid in connected,
                                became_usage_candidate=sid in usage_candidates,recovered=sid in regained))
        if store.state_hash(ns,evaluation)!=frozen:
            raise ValueError('Explanatory evaluation changed the graph')
    if digest(snapshot)!=checksum or any(not row['cached'] for row in cache.log):
        raise ValueError('Audit requested new inference or modified a frozen file')
    return checks,missing_rows


def run(root, trial, output):
    prior = read_json(trial)
    stats, failures = {}, {}
    for folder,protocol,_,_,_ in fixtures(root):
        ns = protocol['namespace']
        if prior['protocol']['inputs'][ns]['snapshot_sha256']!=digest(folder/'memory.sqlite'):
            raise ValueError('The frozen input changed after the verified feedback run')
        stats[ns],failures[ns] = audit(folder,ns,prior['dialogues'][ns])
        print(ns,stats[ns]['dataset']['support_annotations'],flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,dict(trial_sha256=digest(trial),code_sha256=digest(Path(__file__)),
                           summary=stats,missing_source_cases=failures,model_requests=0,
                           scope='Counts are missing source occurrences per evaluation question, reported '
                                 'separately by support order and feedback arm. A usage candidate can already have '
                                 'been in the static pool. This audit does not claim attribution of all recovered evidence.'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--trial',type=Path,default=ROOT/'runs/public_verified_feedback/recall.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(args.runs,args.trial,args.output)
