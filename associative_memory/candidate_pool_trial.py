"""Separate candidate coverage from what survives the final context budget."""
import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean

from .adjacent_evidence_trial import inputs
from .budget import count_tokens
from .cli import read_json, write_json
from .config import Config
from .model_cache import ROOT, SemanticEncoder
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_diversity_trial import pack
from .usage_gate_replay import OfflineEmbeddingCache


WIDTHS = (24,48,96,192)
DIVERSITY = 0.10


def compare(namespace, snapshot, checksum, cases):
    if digest(snapshot)!=checksum:
        raise ValueError('Fixed snapshot changed')
    with Store(snapshot) as source, Store(':memory:') as trial:
        source.conn.backup(trial.conn)
        original = Config(**trial.get_run(namespace+'__compact_paired')['config'])
        if original.direct_k!=48 or original.budget_tokens!=2000 or original.evidence_layout!='compact':
            raise ValueError('The control differs from the original compact profile')
        cache = OfflineEmbeddingCache(original.embedding_digest)
        encoder = SemanticEncoder(cache)
        notes = {m['memory_id']:m for m in trial.list_nodes(namespace)}
        raw = {r['interaction_id']:r for r in trial.list_raw(namespace)}
        ordered = sorted(notes)
        positions = {mid:i for i,mid in enumerate(ordered)}
        vectors = encoder.encode_many([notes[m]['content'] for m in ordered])
        pair_scores = vectors @ vectors.T
        outcomes = []
        for width in WIDTHS:
            cfg = replace(original,direct_k=width)
            rid = f'{namespace}__candidate_pool_{width}'
            trial.create_run(rid,namespace,'vector',cfg.to_dict())
            engine = Retriever(trial,encoder,cfg)
            before = trial.state_hash(namespace,rid)
            for question,labels,expected,qid in cases:
                result = engine.retrieve(rid,question)
                if width==original.direct_k and result['source_ids']!=expected:
                    raise ValueError('Original-width context did not reproduce')
                mids = result['candidate_ids']
                distances = {(a,b):max(0.0,float(pair_scores[positions[a],positions[b]]))
                             for a in mids for b in mids}
                _, diversity_text, diverse = pack(result['ranked'],notes,raw,distances,cfg,DIVERSITY)
                gold = set(labels)
                candidate_sources = {sid for mid in mids for sid in notes[mid]['source_ids']}
                row = dict(namespace=namespace,id=qid,width=width,gold=labels,
                           n_candidate_sources=len(candidate_sources),
                           candidate_recall=len(candidate_sources&gold)/len(gold) if gold else None,
                           complete_candidates=gold<=candidate_sources if gold else None)
                for arm, chosen, tokens in [('greedy',result['source_ids'],result['context_tokens']),
                                             ('diverse',diverse,count_tokens(diversity_text,cfg.tokenizer_sha256))]:
                    if tokens>cfg.budget_tokens:
                        raise ValueError('Packing exceeded the fixed context cap')
                    row[arm] = dict(sources=chosen,tokens=tokens,
                                    recall=len(set(chosen)&gold)/len(gold) if gold else None,
                                    complete=gold<=set(chosen) if gold else None)
                outcomes.append(row)
            if trial.state_hash(namespace,rid)!=before:
                raise ValueError('The query changed frozen state')
            print(namespace,width,'finished',flush=True)
    if digest(snapshot)!=checksum or any(not r['cached'] for r in cache.log):
        raise ValueError('The experiment changed a frozen file or made a model request')
    return outcomes


def summary(rows):
    out = {}
    for width in WIDTHS:
        all_rows = [r for r in rows if r['width']==width]
        annotated = [r for r in all_rows if r['gold']]
        out[str(width)] = dict(n=len(annotated),mean_candidates=mean(r['n_candidate_sources'] for r in all_rows),
                              candidate_recall=100*mean(r['candidate_recall'] for r in annotated))
        for arm in ('greedy','diverse'):
            part = out[str(width)]
            part[arm] = dict(recall=100*mean(r[arm]['recall'] for r in annotated),
                             complete=100*mean(r[arm]['complete'] for r in annotated),
                             tokens=mean(r[arm]['tokens'] for r in all_rows))
    return out


def experiment(budget_run, metadata_run, public_run, output):
    plan = dict(code_sha256=digest(Path(__file__)),budget_run=digest(budget_run),
                metadata_run=digest(metadata_run),benchmark=digest(public_run/'protocol.json'),
                widths=list(WIDTHS),budget=2000,seed_count='unchanged',
                diversity=DIVERSITY,model_requests=0,
                setting='Original enriched embeddings and sparse terms. Fixed label-blind whole-turn packing. '
                        'Previously examined questions.')
    output.mkdir(parents=True,exist_ok=True)
    manifest = output/'protocol.json'
    if manifest.exists() and read_json(manifest)!=plan:
        raise ValueError('The pool-size trial protocol changed')
    if not manifest.exists():
        write_json(manifest,plan)
    cases, tables = [], {}
    for item in inputs(read_json(budget_run),metadata_run,public_run):
        namespace = item[0]
        rows = compare(*item)
        cases.extend(rows)
        tables[namespace]=summary(rows)
        print(namespace,{w:(round(v['candidate_recall'],2),round(v['greedy']['recall'],2),
                             round(v['diverse']['recall'],2)) for w,v in tables[namespace].items()},flush=True)
    write_json(output/'recall.json',dict(protocol=plan,summary=tables,cases=cases))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-run',type=Path,default=ROOT/'runs/evidence_budget_trial/summary.json')
    parser.add_argument('--metadata-run',type=Path,default=ROOT/'runs/note_metadata_replication_49/recall.json')
    parser.add_argument('--public-run',type=Path,default=ROOT/'runs/official_replication_49')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.budget_run,args.metadata_run,args.public_run,args.output)
