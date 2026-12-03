"""Measure the contribution of same-session neighbors at a fixed budget."""
import argparse
from pathlib import Path
import re
from statistics import mean
from unittest.mock import patch

from . import retrieval
from .cli import read_json, write_json
from .config import Config
from .evidence import clean_source, include_adjacent
from .evidence_budget_trial import NAMESPACES, questions
from .model_cache import ROOT, SemanticEncoder
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


def no_neighbors(ranked, notes, sources, seeds):
    return ranked


def contextual_neighbors(ranked, notes, sources, seeds):
    """Keep nearby context for short turns and turns with explicit backward references."""
    def needs_context(mid):
        for sid in notes[mid]['source_ids']:
            text = clean_source(sources[sid]).strip()
            if len(re.findall(r"[A-Za-z0-9']+",text))<=14:
                return True
            if re.match(r'^(he|she|it|they|that|this|those|these|there)\b',text,re.I):
                return True
        return False

    keep = [mid for mid in seeds if needs_context(mid)]
    return include_adjacent(ranked,notes,sources,keep)


def inputs(prior, replication, public_run):
    for ns in NAMESPACES:
        run = ROOT/'runs'/f'opt_{ns.replace("-","")}_paired'
        selected = {r['id']:r for r in prior['rows'] if r['namespace']==ns and r['budget']==2000 and r['mode']=='vector'}
        yield ns,run/'memory.sqlite',prior['provenance'][ns]['snapshot'],[
            (r['question'],selected[r['query_id']]['label'],selected[r['query_id']]['sources'],r['query_id'])
            for r in questions(run)]
    report = read_json(replication)
    spec = report['protocol']
    ns = spec['namespace']
    if digest(public_run/'protocol.json')!=spec['benchmark_sha256']:
        raise ValueError('Metadata results are from a different public run')
    yield ns,public_run/'our_build.sqlite',spec['snapshot_sha256'],[
        (r['question'],r['labeled_sources'],r['enriched']['sources'],r['id']) for r in report['cases']]


def compare(namespace, snapshot, checksum, cases, conditional=False):
    if digest(snapshot)!=checksum:
        raise ValueError('Frozen snapshot differs from the prior evidence result')
    results = []
    with Store(snapshot) as source, Store(':memory:') as trial:
        source.conn.backup(trial.conn)
        cfg = Config(**trial.get_run(namespace+'__compact_paired')['config'])
        if cfg.budget_tokens!=2000 or cfg.evidence_layout!='compact':
            raise ValueError('Expected the frozen 2000-token profile')
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        rid = namespace+'__adjacency_ablation'
        trial.create_run(rid,namespace,'vector',cfg.to_dict())
        retriever = retrieval.Retriever(trial,encoder,cfg)
        selection = {}
        for question,_,expected,qid in cases:
            result = retriever.retrieve(rid,question)
            if result['source_ids']!=expected:
                raise ValueError('The active adjacency control did not reproduce prior retrieval')
            selection[qid] = {'with_neighbors':result}
        variants = {'without_neighbors':no_neighbors}
        if conditional:
            variants['contextual_neighbors'] = contextual_neighbors
        # These branches apply only to the isolated experiment.
        for mode, function in variants.items():
            with patch.object(retrieval,'include_adjacent',function):
                for question,_,_,qid in cases:
                    selection[qid][mode] = retriever.retrieve(rid,question)
        for question,labels,_,qid in cases:
            gold = set(labels)
            metrics = {}
            for arm,r in selection[qid].items():
                sources = set(r['source_ids'])
                recalled = gold.intersection(sources)
                if r['context_tokens']>cfg.budget_tokens:
                    raise ValueError('An experiment arm exceeded the shared budget')
                metrics[arm] = dict(source_ids=r['source_ids'],tokens=r['context_tokens'],
                                    recall=len(recalled)/len(gold) if gold else None,
                                    complete=gold<=sources if gold else None)
            results.append(dict(namespace=namespace,id=qid,question=question,labels=labels,**metrics))
    if digest(snapshot)!=checksum or any(not call['cached'] for call in cache.log):
        raise ValueError('The experiment mutated the snapshot or made an inference request')
    summary = {}
    for arm in ('with_neighbors',*variants):
        measured = [r[arm] for r in results if r['labels']]
        summary[arm] = dict(n=len(measured), recall=100*mean(r['recall'] for r in measured),
                            complete=100*mean(r['complete'] for r in measured))
    summary['difference_points'] = summary['with_neighbors']['recall']-summary['without_neighbors']['recall']
    return summary,results


def trial(budget_path, replication, public_run, output, conditional=False):
    tables, rows = {}, []
    for case in inputs(read_json(budget_path),replication,public_run):
        ns = case[0]
        summary, cases = compare(*case,conditional=conditional)
        tables[ns] = summary
        rows.extend(cases)
        print(ns,summary,flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,dict(budget_trial_sha256=digest(budget_path),replication_sha256=digest(replication),
                           method_sha256=digest(Path(__file__)),model_requests=0,budget=2000,
                           subject='Add or remove only the same-session neighboring-turn step in edge-free compact retrieval.',
                           conditional_rule='Append adjacent turns only for a seed with at most 14 words '
                                            'or a seed turn beginning with a referential pronoun.' if conditional else None,
                           summaries=tables,cases=rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-trial',type=Path,default=ROOT/'runs/evidence_budget_trial/summary.json')
    parser.add_argument('--replication',type=Path,default=ROOT/'runs/note_metadata_replication_49/recall.json')
    parser.add_argument('--public-run',type=Path,default=ROOT/'runs/official_replication_49')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--conditional',action='store_true')
    args = parser.parse_args()
    trial(args.budget_trial,args.replication,args.public_run,args.output,args.conditional)
