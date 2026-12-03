"""Measure evidence saturation and static graph gains across context budgets."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

from .cli import write_json
from .config import Config
from .model_cache import ROOT, SemanticEncoder
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


BUDGETS = (256,512,1024,2000,4000)
NAMESPACES = ('conv-30','conv-26')
MODES = ('vector','static')


def questions(run):
    return [r for r in map(json.loads,(run/'results.jsonl').read_text(encoding='utf-8').splitlines())
            if r['mode']=='after']


def run_conversation(namespace):
    folder = ROOT/'runs'/f'opt_{namespace.replace("-","")}_paired'
    data = ROOT/'data/locomo'/namespace/'evaluation.json'
    labels = {g['query_id']:g for g in json.loads(data.read_text(encoding='utf-8'))['namespaces'][namespace]}
    queries = questions(folder)
    if len(queries)!=len(labels) or {r['query_id'] for r in queries}!=set(labels):
        raise ValueError('Question manifest mismatch')
    source_path = folder/'memory.sqlite'
    before = digest(source_path)
    results = []
    with Store(source_path) as source, Store(':memory:') as trial:
        source.conn.backup(trial.conn)
        rid = namespace+'__compact_paired'
        config = Config(**trial.get_run(rid)['config'])
        cache = OfflineEmbeddingCache(config.embedding_digest)
        encoder = SemanticEncoder(cache)
        notes = {n['memory_id']:n['source_ids'] for n in trial.list_nodes(namespace)}
        for budget in BUDGETS:
            # At higher token limits the inherited byte limit could become binding.
            cfg = replace(config,budget_tokens=budget,budget_bytes=100000)
            for mode in MODES:
                run_id = f'{namespace}-budget-{mode}-{budget}'
                trial.create_run(run_id,namespace,mode,cfg.to_dict())
                retriever = Retriever(trial,encoder,cfg)
                for q in queries:
                    gold = labels[q['query_id']]
                    if q['question']!=gold['query']:
                        raise ValueError('Frozen question differs from labels')
                    actual = retriever.retrieve(run_id,q['question'])
                    if actual['context_tokens']>budget:
                        raise ValueError('Context token limit exceeded')
                    if (budget==2000 and mode=='static' and q['retrieval']['context']!=actual['context']):
                        raise ValueError('Fixed 2000-token result differs from published evidence')
                    retrieved = set(actual['source_ids'])
                    candidates = {s for mid in actual['candidate_ids'] for s in notes[mid]}
                    labeled = set().union(*map(set,gold['evidence_sets']))
                    results.append(dict(namespace=namespace,id=q['query_id'],budget=budget,mode=mode,
                                        category=gold['category'],tokens=actual['context_tokens'], sources=actual['source_ids'],
                                        label=sorted(labeled),recall=len(retrieved&labeled)/len(labeled) if labeled else None,
                                        ceiling=len(candidates&labeled)/len(labeled) if labeled else None,
                                        complete=labeled <= retrieved if labeled else None))
            print(namespace, budget, 'retrieval complete', flush=True)
    if digest(source_path)!=before:
        raise ValueError('Existing memory snapshot changed')
    return results, dict(snapshot=before, labels=digest(data), cached_vectors=len(cache.log))


def main(out):
    totals, provenance, tables = [], {}, {}
    for ns in NAMESPACES:
        rows, provenance[ns] = run_conversation(ns)
        totals.extend(rows)
        tables[ns] = {}
        for budget in BUDGETS:
            results = {}
            for mode in MODES:
                cells = [r for r in rows if r['budget']==budget and r['mode']==mode]
                observed = [r for r in cells if r['recall'] is not None]
                results[mode] = dict(n=len(cells), n_evidence=len(observed), tokens=mean(r['tokens'] for r in cells),
                                     recall=100*mean(r['recall'] for r in observed),
                                     complete=100*mean(r['complete'] for r in observed),
                                     candidate_recall_ceiling=100*mean(r['ceiling'] for r in observed))
            tables[ns][str(budget)] = results
            print(ns,budget,*(f'{m} {s["recall"]:.2f}%/{s["complete"]:.2f}%'
                              for m,s in results.items()),flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    write_json(out,dict(provenance=provenance,budgets=BUDGETS,model_requests=0,
                        method='Compact hybrid retrieval with neighboring turns, with and without the static graph.',
                        evidence_metric='Fraction of marked original turns retrieved, averaged across questions.',
                        tables=tables, rows=totals))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)
