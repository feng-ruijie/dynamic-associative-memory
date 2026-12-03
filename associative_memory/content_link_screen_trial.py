"""Estimate what survives if only half of the notes request content links."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .adjacent_evidence_trial import inputs
from .cli import read_json, write_json
from .config import Config
from .embedding import representation
from .model_cache import ROOT, SemanticEncoder
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


RULES = ('nearest_half','entity_half','length_half','hash_half')


class ContentEdges:
    def __init__(self, store, allowed):
        self.store = store
        self.allowed = frozenset(allowed)

    def __getattr__(self, attr):
        return getattr(self.store,attr)

    def list_semantic_edges(self, namespace):
        return [e for e in self.store.list_semantic_edges(namespace) if e['node_hi'] in self.allowed]


def candidates_for_screening(notes, encoder, namespace):
    vectors = encoder.encode_many([representation(n) for n in notes])
    prior_entities = set()
    rows = []
    for i,note in enumerate(notes):
        explicit = set(note['entity_keys'])
        mid = note['memory_id']
        if i:
            rows.append(dict(id=mid,nearest=float((vectors[:i]@vectors[i]).max()),
                             entity_matches=len(explicit&prior_entities),
                             length=len(note['content'].split()),
                             hash=sha256(f'content-screen:{namespace}:{mid}'.encode()).hexdigest()))
        prior_entities.update(explicit)
    half = len(rows)//2
    keys = {
        'nearest_half':lambda r:(-r['nearest'],r['id']),
        'entity_half':lambda r:(-r['entity_matches'],-r['nearest'],r['id']),
        'length_half':lambda r:(-r['length'],r['id']),
        'hash_half':lambda r:(r['hash'],r['id']),
    }
    return {method:[r['id'] for r in sorted(rows,key=score)[:half]]
            for method,score in keys.items()}


def compare(namespace, snapshot, checksum, case_list):
    if digest(snapshot)!=checksum:
        raise ValueError('The frozen snapshot changed')
    rows = []
    with Store(snapshot) as source, Store(':memory:') as trial:
        source.conn.backup(trial.conn)
        rid = namespace+'__compact_paired'
        config = Config(**trial.get_run(rid)['config'])
        if config.budget_tokens!=2000:
            raise ValueError('The benchmark uses a different evidence budget')
        cache = OfflineEmbeddingCache(config.embedding_digest)
        encoder = SemanticEncoder(cache)
        notes = trial.list_nodes(namespace)
        edges = trial.list_semantic_edges(namespace)
        mids = [n['memory_id'] for n in notes]
        if mids!=sorted(mids) or any(e['node_hi']<=e['node_lo'] or e['builder_version']!='qwen35-local-v1' for e in edges):
            raise ValueError('The later endpoint may not identify the original link request')
        selected = candidates_for_screening(notes,encoder,namespace)
        selected.update(full=mids[1:],none=[])
        engine = {m:Retriever(ContentEdges(trial,selected[m]),encoder,config)
                  for m in ('full',*RULES,'none')}
        jobs = {m:dict(link_calls=len(s),edges=len(engine[m].store.list_semantic_edges(namespace)))
                for m,s in selected.items()}
        frozen = trial.state_hash(namespace,rid)
        for question,labels,expected,qid in case_list:
            outputs = {m:r.retrieve(rid,question) for m,r in engine.items()}
            if outputs['none']['source_ids']!=expected:
                raise ValueError('Removing all edges did not reproduce the baseline vector result')
            row = dict(namespace=namespace,id=qid,question=question,labels=labels)
            gold = set(labels)
            control = outputs['full']['context_hash']
            for method,result in outputs.items():
                if result['context_tokens']>config.budget_tokens:
                    raise ValueError('Screened context exceeded the common budget')
                actual = set(result['source_ids'])
                row[method]=dict(sources=result['source_ids'],tokens=result['context_tokens'],
                                 prompt_same=result['context_hash']==control,context_sha256=result['context_hash'],
                                 recall=len(actual&gold)/len(gold) if gold else None,
                                 complete=gold<=actual if gold else None)
            rows.append(row)
        if trial.state_hash(namespace,rid)!=frozen or any(not c['cached'] for c in cache.log):
            raise ValueError('The experiment altered the original run or requested inference')
    if digest(snapshot)!=checksum:
        raise ValueError('The original snapshot changed')
    summary = {}
    annotated = [r for r in rows if r['labels']]
    for arm,counts in jobs.items():
        summary[arm]=dict(**counts, recall=100*mean(r[arm]['recall'] for r in annotated),
                          complete=100*mean(r[arm]['complete'] for r in annotated),
                          same_prompts=sum(r[arm]['prompt_same'] for r in rows),n=len(rows))
    return summary,selected,rows


def experiment(budget, metadata, public_run, out):
    protocol = dict(code_sha256=digest(Path(__file__)),budget_input_sha256=digest(budget),
                    higher_sample_sha256=digest(metadata),public_protocol_sha256=digest(public_run/'protocol.json'),
                    fraction=0.5,arms=['full',*RULES,'none'],training_dialogue='conv-30',
                    selection='Pick screening rule by largest evidence recall on conv-30, then by preserved prompts.',
                    scope='Estimate savings by omitting only edges produced by skipped later notes. '
                          'Retrieval and stored node metadata stay fixed. No new generation or timing estimate.')
    out.mkdir(parents=True,exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed)!=protocol:
        raise ValueError('Content screening protocol changed')
    if not fixed.exists():
        write_json(fixed,protocol)
    summary, retained, cases = {}, {}, []
    chosen = None
    for arguments in inputs(read_json(budget),metadata,public_run):
        ns = arguments[0]
        result,kept,rows = compare(*arguments)
        summary[ns],retained[ns] = result,kept
        cases.extend(rows)
        if ns=='conv-30':
            chosen = max(RULES,key=lambda m:(result[m]['recall'],result[m]['same_prompts']))
        if chosen is None:
            raise ValueError('The development conversation must be evaluated first')
        print(ns,{m:(round(x['recall'],2),x['same_prompts'],x['link_calls']) for m,x in result.items()},flush=True)
    write_json(out/'recall.json',dict(protocol=protocol,chosen=chosen,summary=summary,retained_notes=retained,cases=cases))
    print('Chosen screening rule:',chosen,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-run',type=Path,default=ROOT/'runs/evidence_budget_trial/summary.json')
    parser.add_argument('--metadata-run',type=Path,default=ROOT/'runs/note_metadata_replication_49/recall.json')
    parser.add_argument('--public-run',type=Path,default=ROOT/'runs/official_replication_49')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.budget_run,args.metadata_run,args.public_run,args.output)
