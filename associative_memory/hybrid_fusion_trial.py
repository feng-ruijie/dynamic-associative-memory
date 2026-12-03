"""Compare how enriched embeddings, source embeddings, and word matches are fused."""
import argparse
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from . import retrieval
from .adjacent_evidence_trial import inputs
from .cli import read_json, write_json
from .config import Config
from .embedding import representation
from .evidence import _bm25
from .model_cache import ROOT, SemanticEncoder
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


PROFILES = {
    'baseline':(0.50,0.25,0.25),
    'more_raw_embedding':(0.30,0.45,0.25),
    'more_lexical':(0.40,0.15,0.45),
    'more_note_embedding':(0.70,0.15,0.15),
    'no_raw_embedding':(0.65,0,0.35),
    'note_embedding_only':(1,0,0),
}
DEVELOPMENT = 'conv-30'


def build_fusion(note_weight, raw_weight, lexical_weight):
    def fuse(query, notes, sources, encoder, note_cosines):
        keys = sorted(notes)
        raw_scores = {}
        if raw_weight and keys:
            texts = [' '.join(sources[sid]['content'] for sid in notes[mid]['source_ids']) for mid in keys]
            raw_scores = dict(zip(keys,encoder.encode_many(texts) @ encoder.encode(query)))
        lexical = _bm25(query,{mid:representation(notes[mid]) for mid in keys}) if lexical_weight else {}
        scores = dict.fromkeys(keys,0.0)
        for weight, channel in [(note_weight,note_cosines),(raw_weight,raw_scores),(lexical_weight,lexical)]:
            if not weight:
                continue
            positives = sorted((mid for mid in keys if channel[mid]>0),key=lambda mid:(-channel[mid],mid))
            for rank,mid in enumerate(positives,1):
                scores[mid] += weight*15/(14+rank)
        return scores

    return fuse


def compare(namespace, snapshot, checksum, cases):
    if digest(snapshot)!=checksum:
        raise ValueError('The snapshot differs from the prior evidence result')
    outcomes = {qid:dict(id=qid,question=question,labels=gold,namespace=namespace)
                for question,gold,_,qid in cases}
    with Store(snapshot) as source, Store(':memory:') as trial:
        source.conn.backup(trial.conn)
        config = Config(**trial.get_run(namespace+'__compact_paired')['config'])
        if config.budget_tokens!=2000 or config.evidence_layout!='compact':
            raise ValueError('Expected the frozen 2000-token profile')
        cache = OfflineEmbeddingCache(config.embedding_digest)
        encoder = SemanticEncoder(cache)
        rid = namespace+'__fusion_trial'
        trial.create_run(rid,namespace,'vector',config.to_dict())
        before = trial.state_hash(namespace,rid)
        retrieve = retrieval.Retriever(trial,encoder,config)
        notes = {n['memory_id']:n['source_ids'] for n in trial.list_nodes(namespace)}
        for profile,weights in PROFILES.items():
            with patch.object(retrieval,'hybrid_scores',build_fusion(*weights)):
                for question,labels,expected,qid in cases:
                    result = retrieve.retrieve(rid,question)
                    if profile=='baseline' and result['source_ids']!=expected:
                        raise ValueError('Experimental fusion does not match the frozen baseline')
                    if result['context_tokens']>config.budget_tokens:
                        raise ValueError('The context exceeded the fixed budget')
                    gold = set(labels)
                    cited = set(result['source_ids'])
                    candidates = {sid for mid in result['candidate_ids'] for sid in notes[mid]}
                    outcomes[qid][profile] = dict(sources=result['source_ids'],tokens=result['context_tokens'],
                        recall=len(cited&gold)/len(gold) if gold else None,
                        complete=gold<=cited if gold else None,
                        candidate_recall=len(candidates&gold)/len(gold) if gold else None)
        if trial.state_hash(namespace,rid)!=before or any(not call['cached'] for call in cache.log):
            raise ValueError('Frozen replay mutated state or called a model')
    if digest(snapshot)!=checksum:
        raise ValueError('Source snapshot changed')
    return list(outcomes.values())


def summarize(cases):
    annotated = [r for r in cases if r['labels']]
    by_profile = {}
    for profile in PROFILES:
        values = [r[profile] for r in annotated]
        deltas = [r[profile]['recall']-r['baseline']['recall'] for r in annotated]
        by_profile[profile] = dict(n=len(values),recall=100*mean(v['recall'] for v in values),
                                   complete=100*mean(v['complete'] for v in values),
                                   candidate_recall=100*mean(v['candidate_recall'] for v in values),
                                   mean_tokens=mean(r[profile]['tokens'] for r in cases),
                                   wins=sum(d>0 for d in deltas),losses=sum(d<0 for d in deltas))
    return by_profile


def experiment(budget, metadata, public_run, output):
    plan = dict(code_sha256=digest(Path(__file__)),prior_budget_sha256=digest(budget),
                metadata_sha256=digest(metadata),public_protocol_sha256=digest(public_run/'protocol.json'),
                profiles={k:list(v) for k,v in PROFILES.items()},budget=2000,model_requests=0,
                channels=['enriched note vector','raw source vector','word matches'],
                fitting='Prefer high evidence recall on conv-30. Exact ties keep the earlier profile, starting with baseline.',
                evaluation='Reused public question sets. The compact evidence renderer and support windows stay fixed.')
    output.mkdir(parents=True,exist_ok=True)
    protocol = output/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('Fusion experiment protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    summaries, rows = {}, []
    chosen = None
    for case in inputs(read_json(budget),metadata,public_run):
        namespace = case[0]
        records = compare(*case)
        current = summarize(records)
        if namespace==DEVELOPMENT:
            chosen = max(PROFILES,key=lambda profile:current[profile]['recall'])
        if chosen is None:
            raise ValueError('Must fit the rule before evaluating the other dialogues')
        rows.extend(records)
        summaries[namespace]=current
        print(namespace,{k:round(v['recall'],2) for k,v in current.items()},flush=True)
    write_json(output/'recall.json',dict(protocol=plan,selected_profile=chosen,summaries=summaries,cases=rows))
    print('Development selection:',chosen,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-run',type=Path,default=ROOT/'runs/evidence_budget_trial/summary.json')
    parser.add_argument('--metadata-run',type=Path,default=ROOT/'runs/note_metadata_replication_49/recall.json')
    parser.add_argument('--public-run',type=Path,default=ROOT/'runs/official_replication_49')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.budget_run,args.metadata_run,args.public_run,args.output)
