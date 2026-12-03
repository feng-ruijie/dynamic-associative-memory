"""Isolate the retrieval value of model-generated note metadata."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .cli import read_json, write_json
from .config import Config
from .embedding import representation
from .evidence_budget_trial import NAMESPACES, questions
from .model_cache import ROOT, SemanticEncoder
from .official_pilot import SOURCE
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


class RawNotesView:
    def __init__(self, store, keep=()):
        self.store = store
        self.keep = frozenset(keep)

    def __getattr__(self, name):
        return getattr(self.store, name)

    def list_nodes(self, namespace):
        return [note if note['memory_id'] in self.keep else dict(note, context='', keywords=[], entity_keys=[])
                for note in self.store.list_nodes(namespace)]


class RawNoteRetriever(Retriever):
    def _similarities(self, query, records, raw_mode):
        # Encode the exact source text rather than a whitespace-only metadata suffix.
        return super()._similarities(query, records, raw_mode=True)


class EnrichedDenseRetriever(Retriever):
    def __init__(self, store, encoder, config, notes):
        super().__init__(store,encoder,config)
        self.enriched = {note['memory_id']:note for note in notes}

    def _similarities(self, query, records, raw_mode):
        # The outer notes view controls lexical scoring; dense ranking sees the originals.
        return super()._similarities(query, {mid:self.enriched[mid] for mid in records}, raw_mode)


class SelectiveMetadataRetriever(Retriever):
    def _similarities(self, query, records, raw_mode):
        inputs = {mid:dict(record,content=representation(record)) if mid in self.store.keep else record
                  for mid,record in records.items()}
        return super()._similarities(query,inputs,raw_mode=True)


def selective_subsets(notes, namespace):
    size = len(notes)//2
    if not size:
        raise ValueError('A half-corpus comparison needs at least two notes')
    lengths = sorted(notes, key=lambda n:(len(n['content'].split()),n['memory_id']))
    hashed = sorted(notes,key=lambda n:sha256(f"metadata-v1:{namespace}:{n['memory_id']}".encode()).digest())
    return {arm:[n['memory_id'] for n in subset]
            for arm,subset in [('short_turns',lengths[:size]),('long_turns',lengths[-size:]),('hashed_sample',hashed[:size])]}


def evaluate(path, namespace, cases, snapshot_digest, *, published=None, factorial=False, selective=False):
    initial = digest(path)
    if initial!=snapshot_digest:
        raise ValueError('The source snapshot differs from the fixed input')
    pending = []
    with Store(path) as source, Store(':memory:') as trial:
        source.conn.backup(trial.conn)
        cfg = Config(**trial.get_run(namespace+'__compact_paired')['config'])
        if cfg.budget_tokens!=2000 or cfg.evidence_layout!='compact':
            raise ValueError('Expected the fixed 2000-token retrieval profile')
        known_raw = {r['interaction_id']:r['content'] for r in trial.list_raw(namespace)}
        notes = trial.list_nodes(namespace)
        if (len(notes)!=len(known_raw)
                or {n['source_ids'][0] for n in notes if len(n['source_ids'])==1}!=set(known_raw)
                or any(n['content']!=known_raw[n['source_ids'][0]] for n in notes)):
            raise ValueError('Metadata comparison needs one preserved note per source')
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        rid = namespace+'__metadata_ablation'
        trial.create_run(rid,namespace,'vector',cfg.to_dict())
        raw_view = RawNotesView(trial)
        retrievers = dict(enriched=Retriever(trial,encoder,cfg),raw_only=RawNoteRetriever(raw_view,encoder,cfg))
        subsets = selective_subsets(notes,namespace) if selective else {}
        for arm,keep in subsets.items():
            retrievers[arm] = SelectiveMetadataRetriever(RawNotesView(trial,keep),encoder,cfg)
        if factorial:
            retrievers['dense_metadata'] = EnrichedDenseRetriever(raw_view,encoder,cfg,notes)
            retrievers['lexical_metadata'] = RawNoteRetriever(trial,encoder,cfg)
        before = trial.state_hash(namespace,rid)
        for case in cases:
            outcomes = {}
            for arm,engine in retrievers.items():
                result = engine.retrieve(rid,case['question'])
                if result['context_tokens']>cfg.budget_tokens:
                    raise ValueError('Retrieval exceeded the context budget')
                outcomes[arm] = dict(sources=result['source_ids'],tokens=result['context_tokens'])
            if published is not None:
                earlier = published[case['id']]
                if outcomes['enriched']!=dict(sources=earlier['sources'],tokens=earlier['tokens']):
                    raise ValueError('Enriched retrieval did not reproduce the earlier result')
            pending.append(outcomes)
        if trial.state_hash(namespace,rid)!=before or any(not r['cached'] for r in cache.log):
            raise ValueError('A frozen run was modified or called a model')
    if digest(path)!=initial:
        raise ValueError('Source snapshot changed')
    rows = []
    for case,outcomes in zip(cases,pending):
        gold = set(case['labeled_sources'])
        if not gold <= set(known_raw):
            gold = set()
        for outcome in outcomes.values():
            found = gold.intersection(outcome['sources'])
            outcome.update(recall=len(found)/len(gold) if gold else None, complete=found==gold if gold else None)
        rows.append(dict(case,namespace=namespace,labeled_sources=sorted(gold),**outcomes))
    summary = {}
    for arm in retrievers:
        observations = [r[arm] for r in rows if r[arm]['recall'] is not None]
        summary[arm] = dict(recall=100*mean(r['recall'] for r in observations),
                            complete=100*mean(r['complete'] for r in observations),
                            mean_tokens=mean(r[arm]['tokens'] for r in rows))
        if arm in subsets:
            summary[arm]['notes_with_metadata'] = len(subsets[arm])
            summary[arm]['total_notes'] = len(notes)
    deltas = [r['raw_only']['recall']-r['enriched']['recall'] for r in rows if r['labeled_sources']]
    summary['paired'] = dict(n=len(deltas), difference_points=100*mean(deltas),
                             better=sum(d>0 for d in deltas), worse=sum(d<0 for d in deltas),
                             changed_evidence=sum(r['enriched']['sources']!=r['raw_only']['sources'] for r in rows))
    return summary,rows


def experiment(budget_run, output, factorial=False, selective=False):
    previous = read_json(budget_run)
    methods = {name:{r['id']:r for r in previous['rows']
                     if r['namespace']==name and r['budget']==2000 and r['mode']=='vector'}
               for name in NAMESPACES}
    summaries, cases = {}, []
    for ns in NAMESPACES:
        run = ROOT/'runs'/f'opt_{ns.replace("-","")}_paired'
        arms = methods[ns]
        selected = [dict(id=r['query_id'],question=r['question'],category=arms[r['query_id']]['category'],
                         labeled_sources=arms[r['query_id']]['label']) for r in questions(run)]
        summary, rows = evaluate(run/'memory.sqlite',ns,selected,previous['provenance'][ns]['snapshot'],
                                 published=arms,factorial=factorial,selective=selective)
        summaries[ns]=summary
        cases.extend(rows)
        print(ns,summary,flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,dict(budget_trial_sha256=digest(budget_run), experiment_sha256=digest(Path(__file__)),
                           provenance=previous['provenance'],budget=2000, model_requests=0,
                           comparison='Same edge-free hybrid retrieval and packing; vary the metadata in indexed note text.',
                           channels=dict(enriched=['dense','lexical'],raw_only=[],**(
                               dict(dense_metadata=['dense'],lexical_metadata=['lexical']) if factorial else {})),
                           selective_plans=['Shortest half by word count','Longest half by word count',
                                            'Deterministic hash sample of equal size'] if selective else [],
                           selective_scope='Removing archived metadata estimates retrieval effect. '
                                           'Generation time and different batching are unevaluated.',
                           summaries=summaries,cases=cases))


def replicate(run, output):
    comparison = read_json(run/'protocol.json')
    build = read_json(run/'our_build.json')
    source_hash = digest(SOURCE)
    if source_hash!=comparison['source_sha256']:
        raise ValueError('Corpus changed from the planned public comparison')
    sample = read_json(SOURCE)[comparison['sample_index']]
    selected = [i for i in comparison['questions'] if sample['qa'][i]['category']!=5]
    spec = dict(benchmark_sha256=digest(run/'protocol.json'), code_sha256=digest(Path(__file__)),
                source_sha256=source_hash,snapshot_sha256=build['snapshot_sha256'],
                namespace=sample['sample_id'], questions=selected, budget=2000,
                primary='Difference in marked evidence recall between all metadata and raw-only retrieval.',
                diagnostics=['Dense-only and lexical-only metadata','Metadata on half of the corpus by fixed rules'],
                uses_only_cached_embeddings=True)
    output.mkdir(parents=True,exist_ok=True)
    protocol = output/'protocol.json'
    if protocol.exists() and read_json(protocol)!=spec:
        raise ValueError('Metadata replication protocol changed')
    if not protocol.exists():
        if (run/'scores.json').exists():
            raise ValueError('Metadata replication must be registered before the public benchmark is scored')
        write_json(protocol,spec)
    cases = [dict(id=f'q{i:04}',question=sample['qa'][i]['question'],category=sample['qa'][i]['category'],
                  labeled_sources=sample['qa'][i]['evidence']) for i in selected]
    summary, rows = evaluate(run/'our_build.sqlite',spec['namespace'],cases,build['snapshot_sha256'],
                             factorial=True,selective=True)
    write_json(output/'recall.json',dict(protocol=spec,summary=summary,cases=rows,model_requests=0))
    print(spec['namespace'],summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-run',type=Path,default=ROOT/'runs/evidence_budget_trial/summary.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--replication',type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--factorial',action='store_true')
    group.add_argument('--selective',action='store_true')
    args = parser.parse_args()
    if args.replication:
        replicate(args.replication,args.output)
    else:
        experiment(args.budget_run,args.output,args.factorial,args.selective)
