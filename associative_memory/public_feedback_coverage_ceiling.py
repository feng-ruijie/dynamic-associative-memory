"""Measure one-hop opportunities even with every annotated support pair enabled."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from .cli import read_json, write_json
from .config import Config
from .model_cache import ROOT, SemanticEncoder
from .public_usage_replay import fixtures
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


def examine(folder, spec, qa, history, prior):
    ns = spec['namespace']
    memory = folder/'memory.sqlite'
    fingerprint = digest(memory)
    with Store(memory) as store:
        run = ns+'__compact_paired'
        config = Config(**store.get_run(run)['config'])
        cache = OfflineEmbeddingCache(config.embedding_digest)
        engine = Retriever(store,SemanticEncoder(cache),config)
        notes = {r['memory_id']:set(r['source_ids']) for r in store.list_nodes(ns)
                 if r['index_status']!='rejected'}
        raw = {r['interaction_id'] for r in store.list_raw(ns)}
        graph = defaultdict(set)
        usable_supports = 0
        for i in history:
            gold = set(qa[i].get('evidence') or [])
            if len(gold)<2 or not gold<=raw:
                continue
            annotated = [mid for mid,refs in notes.items() if refs<=gold]
            pairs = [(lo,hi) for lo,hi in combinations(annotated,2) if notes[lo]!=notes[hi]]
            if pairs:
                usable_supports += 1
            for a,b in pairs:
                graph[a].add(b)
                graph[b].add(a)
        maximum_endpoints = {sid for mid in graph for sid in notes[mid]}
        totals = Counter()
        outcome = []
        for row in prior['cases']:
            if not row['gold']:
                continue
            frozen = engine.retrieve(run,row['question'])
            if frozen['source_ids']!=row['static']['sources']:
                raise ValueError('Static retrieval differed from the earlier feedback trial')
            missed = set(row['gold'])-set(frozen['source_ids'])
            attached = {sid for mid in {m for seed in frozen['seeds'] for m in graph.get(seed,())}
                        for sid in notes[mid]}
            counts = dict(missed=len(missed),on_any_support_pair=len(missed&maximum_endpoints),
                          attached_to_a_seed=len(missed&attached))
            totals.update(counts)
            outcome.append(dict(index=row['index'],question=row['question'],missing=sorted(missed),
                                on_support_pair=sorted(missed&maximum_endpoints),seed_reachable=sorted(missed&attached)))
    if digest(memory)!=fingerprint or any(not r['cached'] for r in cache.log):
        raise ValueError('Coverage audit changed a snapshot or made a model request')
    return dict(annotated_questions=len(outcome),supports_with_annotated_pairs=usable_supports,
                possible_edges=sum(len(v) for v in graph.values())//2,**totals),outcome


def experiment(root, previous, output):
    prior = read_json(previous)
    results = {}
    for folder,spec,qa,history,_ in fixtures(root):
        ns = spec['namespace']
        if prior['protocol']['inputs'][ns]['snapshot_sha256']!=digest(folder/'memory.sqlite'):
            raise ValueError('The original retrieval snapshot changed')
        summary,cases = examine(folder,spec,qa,history,prior['dialogues'][ns])
        results[ns] = dict(summary=summary,cases=cases)
        print(ns,summary,flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,dict(feedback_trial_sha256=digest(previous),method_sha256=digest(Path(__file__)),
                           model_requests=0,dialogues=results,
                           scope='Use every pair of notes mapping to distinct annotated sources in '
                                 'each support question, regardless of retrieval, decay and edge cap. '
                                 'This is generous one-hop coverage analysis at the actual evaluation seeds. '
                                 'It does not predict achievable answer accuracy.'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--previous',type=Path,default=ROOT/'runs/public_verified_feedback/recall.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.runs,args.previous,args.output)
