"""Replay the same public retrieval candidates with alternative budget packing."""
import argparse
from pathlib import Path
from statistics import mean, median

from .adjacent_evidence_trial import inputs
from .budget import count_tokens
from .cli import read_json, write_json
from .config import Config
from .evidence import source_context
from .model_cache import ROOT, SemanticEncoder
from .retrieval import Retriever, build_context
from .store import Store
from .usage_data import digest
from .usage_diversity_trial import pack
from .usage_gate_replay import OfflineEmbeddingCache


DIVERSITY = (0.05,0.10,0.20)
COST_POWERS = (0.15,0.30,0.50)
DEVELOPMENT = 'conv-30'


def cost_adjusted(ranked, lengths, power):
    """Keep the two leading matches and discount the cost of the rest."""
    scale = median(lengths[row['memory_id']] for row in ranked)
    reranked = [dict(r,score=r['score']*(scale/lengths[r['memory_id']])**power)
                for r in ranked[2:]]
    highest = max((r['score'] for r in reranked),default=0)
    anchors = [dict(r,score=highest+2-i) for i,r in enumerate(ranked[:2])]
    return anchors+sorted(reranked,key=lambda row:(-row['score'],row['memory_id']))


def measure(source_ids, tokens, gold):
    found = gold.intersection(source_ids)
    return dict(sources=source_ids,tokens=tokens,recall=len(found)/len(gold) if gold else None,
                complete=gold<=set(source_ids) if gold else None)


def compare(namespace, snapshot, checksum, case_list):
    if digest(snapshot)!=checksum:
        raise ValueError('Frozen snapshot differs from the previous retrieval results')
    results = []
    with Store(snapshot) as source, Store(':memory:') as trial:
        source.conn.backup(trial.conn)
        cfg = Config(**trial.get_run(namespace+'__compact_paired')['config'])
        if cfg.budget_tokens!=2000 or cfg.evidence_layout!='compact':
            raise ValueError('Expected the original compact context budget')
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        notes = {n['memory_id']:n for n in trial.list_nodes(namespace)}
        raw = {r['interaction_id']:r for r in trial.list_raw(namespace)}
        lengths = {mid:max(1,count_tokens(build_context([node],raw,layout=cfg.evidence_layout)[0],
                                        cfg.tokenizer_sha256)) for mid,node in notes.items()}
        ids = sorted(notes)
        vectors = encoder.encode_many([notes[mid]['content'] for mid in ids])
        positions = {mid:i for i,mid in enumerate(ids)}
        cosine = vectors @ vectors.T
        rid = namespace+'__rerank_trial'
        trial.create_run(rid,namespace,'vector',cfg.to_dict())
        engine = Retriever(trial,encoder,cfg)
        state = trial.state_hash(namespace,rid)
        for question,annotation,expected,qid in case_list:
            base = engine.retrieve(rid,question)
            ranked = base['ranked']
            if base['source_ids']!=expected or not ranked:
                raise ValueError('The frozen baseline did not reproduce')
            mid_list = [r['memory_id'] for r in ranked]
            similarities = {(a,b):max(float(cosine[positions[a],positions[b]]),0.0)
                            for a in mid_list for b in mid_list}
            selected,text,ids0 = pack(ranked,notes,raw,similarities,cfg,0)
            if (selected,text,ids0)!=(base['selected_ids'],base['context'],base['source_ids']):
                raise ValueError('Experimental packing did not reproduce the original at zero weight')
            outputs = {'baseline':(text,ids0)}
            strategies = {f'diversity_{p:g}':(ranked,p) for p in DIVERSITY}
            strategies.update({f'cost_{p:g}':(cost_adjusted(ranked,lengths,p),0) for p in COST_POWERS})
            for method,(ordering,penalty) in strategies.items():
                _,text,ids1 = pack(ordering,notes,raw,similarities,cfg,penalty)
                outputs[method] = text,ids1

            gold = set(annotation)
            candidates = {sid for mid in mid_list for sid in notes[mid]['source_ids']}
            gold_text,_ = source_context([dict(source_ids=sorted(candidates&gold))],raw)
            gold_tokens = count_tokens(gold_text,cfg.tokenizer_sha256) if gold else None
            row = dict(id=qid,namespace=namespace,question=question,labels=annotation,
                       candidate_recall=len(candidates&gold)/len(gold) if gold else None,
                       all_labels_in_candidates=gold<=candidates if gold else None,
                       known_candidate_gold_tokens=gold_tokens)
            for method,(text,selected_sources) in outputs.items():
                tokens = count_tokens(text,cfg.tokenizer_sha256)
                if tokens>cfg.budget_tokens:
                    raise ValueError('An output exceeded the shared token budget')
                row[method] = measure(selected_sources,tokens,gold)
            results.append(row)
        if trial.state_hash(namespace,rid)!=state or any(not call['cached'] for call in cache.log):
            raise ValueError('Read-only replay changed state or made a request')
    if digest(snapshot)!=checksum:
        raise ValueError('Frozen source snapshot changed')
    return results


def summarize(rows, methods):
    labeled = [r for r in rows if r['labels']]
    summary = {}
    for method in methods:
        measurements = [r[method] for r in labeled]
        delta = [r[method]['recall']-r['baseline']['recall'] for r in labeled]
        summary[method] = dict(n=len(measurements),recall=100*mean(r['recall'] for r in measurements),
                               complete=100*mean(r['complete'] for r in measurements),
                               mean_tokens=mean(r[method]['tokens'] for r in rows),wins=sum(d>0 for d in delta),
                               losses=sum(d<0 for d in delta),difference_points=100*mean(delta))
    incomplete = [r for r in labeled if not r['baseline']['complete']]
    diagnostics = dict(candidate_recall=100*mean(r['candidate_recall'] for r in labeled),
                       baseline_incomplete=len(incomplete),
                       incomplete_and_all_labels_in_candidates=sum(r['all_labels_in_candidates'] for r in incomplete),
                       largest_candidate_gold_tokens=max(r['known_candidate_gold_tokens'] for r in labeled))
    return dict(arms=summary,diagnostics=diagnostics)


def experiment(budget_run, metadata_run, public_run, output):
    methods = ['baseline',*[f'diversity_{p:g}' for p in DIVERSITY],*[f'cost_{p:g}' for p in COST_POWERS]]
    plan = dict(code_sha256=digest(Path(__file__)),budget_run_sha256=digest(budget_run),
                metadata_run_sha256=digest(metadata_run),benchmark_sha256=digest(public_run/'protocol.json'),
                methods=methods,budget=2000,fitting_dialogue=DEVELOPMENT,
                selection='Pick greatest evidence recall within each family on development. '
                          'Break ties with baseline, then smaller penalty or cost weight.',
                scope='Previously examined conversations and questions. No model requests. '
                      'All methods share frozen candidate pools and original whole-turn serialization.')
    output.mkdir(parents=True,exist_ok=True)
    fixed = output/'protocol.json'
    if fixed.exists() and read_json(fixed)!=plan:
        raise ValueError('Reranking protocol changed')
    if not fixed.exists():
        write_json(fixed,plan)
    summaries, rows = {}, []
    selected = {}
    for namespace,snapshot,checksum,cases in inputs(read_json(budget_run),metadata_run,public_run):
        corpus = compare(namespace,snapshot,checksum,cases)
        rows.extend(corpus)
        summary = summarize(corpus,methods)
        summaries[namespace] = summary
        if namespace==DEVELOPMENT:
            for family in ('diversity','cost'):
                choices = [m for m in methods if m=='baseline' or m.startswith(family)]
                selected[family] = max(choices,key=lambda m:summary['arms'][m]['recall'])
        if not selected:
            raise ValueError('Must choose the fitting rule before processing other conversations')
        print(namespace,summary['diagnostics'],{m:round(summary['arms'][m]['recall'],2)
                                               for m in methods},flush=True)
    write_json(output/'recall.json',dict(protocol=plan,selected=selected,summary=summaries,cases=rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-run',type=Path,default=ROOT/'runs/evidence_budget_trial/summary.json')
    parser.add_argument('--metadata-run',type=Path,default=ROOT/'runs/note_metadata_replication_49/recall.json')
    parser.add_argument('--public-run',type=Path,default=ROOT/'runs/official_replication_49')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.budget_run,args.metadata_run,args.public_run,args.output)
