"""Test whether earlier requests can supply evidence missing from static retrieval."""
import argparse
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from .cli import read_json, write_json
from .config import Config
from .model_cache import ROOT, SemanticEncoder
from .public_usage_replay import fixtures
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


ROUTED_REQUESTS = 3
SUPPORT_DEPTHS = (2, 6, 40)


def chance(population, hits):
    """Exact chance that at least one of three uniformly drawn requests contains a source."""
    return 1-comb(population-hits,ROUTED_REQUESTS)/comb(population,ROUTED_REQUESTS)


def retrieve(folder, ns, prior, references):
    snapshot = folder/'memory.sqlite'
    checksum = digest(snapshot)
    with Store(snapshot) as store:
        run = ns+'__compact_paired'
        cfg = Config(**store.get_run(run)['config'])
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        engine = Retriever(store,encoder,cfg)
        notes = {n['memory_id']:n['source_ids'] for n in store.list_nodes(ns)}
        history_vectors = np.stack([encoder.encode(item['question']) for item in prior])
        source_by_history = {}
        for depth in SUPPORT_DEPTHS:
            source_by_history[depth] = {
                item['index']:{sid for mid in item['shown'][:depth] for sid in notes[mid]} for item in prior}
        by_depth = {depth:Counter(sid for sources in rows.values() for sid in sources)
                    for depth,rows in source_by_history.items()}
        retrieved = []
        for row in references:
            result = engine.retrieve(run,row['question'])
            if result['source_ids']!=row['static']['sources']:
                raise ValueError('The static baseline returned a different context')
            scores = history_vectors @ encoder.encode(row['question'])
            choices = sorted(range(len(prior)),key=lambda i:(-float(scores[i]),prior[i]['index']))[:ROUTED_REQUESTS]
            inherited = [prior[i]['index'] for i in choices]
            candidates = {sid for mid in result['candidate_ids'] for sid in notes[mid]}
            retrieved.append((row,inherited,candidates))
    if digest(snapshot)!=checksum or any(not r['cached'] for r in cache.log):
        raise ValueError('The replay changed a frozen file or made a model request')
    results = []
    for row,inherited,candidates in retrieved:
        if not row['gold']:
            continue
        gold = set(row['gold'])
        missed = gold-set(row['static']['sources'])
        parts = {}
        for depth,sources in source_by_history.items():
            offered = set().union(*(sources[i] for i in inherited))
            match = missed & offered
            parts[str(depth)] = dict(available=sorted(match),new_candidates=sorted(match-candidates),
                                     any_history=sorted(missed & set(by_depth[depth])),
                                     chance_count=sum(chance(len(prior),by_depth[depth][sid]) for sid in missed))
        results.append(dict(index=row['index'],question=row['question'],missing=sorted(missed),
                            routed_supports=inherited,depths=parts))
    return results


def summarize(rows):
    missing = sum(len(r['missing']) for r in rows)
    summary = {}
    for depth in SUPPORT_DEPTHS:
        cells = [r['depths'][str(depth)] for r in rows]
        recovered = sum(len(v['available']) for v in cells)
        summary[str(depth)] = dict(annotated_questions=len(rows),missing_source_instances=missing,
                                   recovered_candidates=recovered,
                                   outside_static_candidates=sum(len(v['new_candidates']) for v in cells),
                                   random_expected_candidates=sum(v['chance_count'] for v in cells),
                                   all_history_candidates=sum(len(v['any_history']) for v in cells))
    return summary


def experiment(root, previous, output):
    prior = read_json(previous)
    plan = dict(code_sha256=digest(Path(__file__)),prior_sha256=digest(previous),support_depths=list(SUPPORT_DEPTHS),
                routed_count=ROUTED_REQUESTS,
                hypothesis='The three most similar historical requests offer more missing evidence than '
                           'three uniformly drawn requests from the same stored history.',
                control='Exact expected number of missing sources for uniform draws without replacement.',
                primary='Number of missing source occurrences offered by the two leading notes per chosen request.',
                scope='Evaluate raw candidate coverage before ranking and budget selection. Routing uses no annotations.')
    output.mkdir(parents=True,exist_ok=True)
    protocol = output/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The history routing protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    results = {}
    for folder,spec,_,earlier,_ in fixtures(root):
        ns = spec['namespace']
        trial = prior['dialogues'][ns]
        if ([item['index'] for item in trial['support']]!=earlier
                or prior['protocol']['inputs'][ns]['snapshot_sha256']!=digest(folder/'memory.sqlite')):
            raise ValueError('Historical input differs from the earlier trial')
        rows = retrieve(folder,ns,trial['support'],trial['cases'])
        summary = summarize(rows)
        results[ns]=dict(summary=summary,cases=rows)
        print(ns,summary,flush=True)
    write_json(output/'coverage.json',dict(protocol=plan,dialogues=results,model_requests=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--previous',type=Path,default=ROOT/'runs/public_verified_feedback/recall.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.runs,args.previous,args.output)
