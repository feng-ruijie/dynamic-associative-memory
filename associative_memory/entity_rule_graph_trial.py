"""Compare content links built from existing entity keys with generated links."""
import argparse
from collections import defaultdict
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


RULES = {'entity':-1.0,'entity_similarity':0.60}
EARLIER_NEIGHBORS = 5
ARMS = ('vector','generated',*RULES)


class Graph:
    def __init__(self, store, namespace, edges):
        self.store,self.namespace,self.edges = store,namespace,edges

    def __getattr__(self, name):
        return getattr(self.store,name)

    def list_semantic_edges(self, namespace):
        if self.namespace!=namespace:
            raise ValueError('Experimental graph is for a different dialogue')
        return self.edges


def rule_edges(notes, encoder):
    prior = defaultdict(set)
    vectors = encoder.encode_many([representation(n) for n in notes])
    graphs = {rule:[] for rule in RULES}
    for pos,note in enumerate(notes):
        entities = {k.casefold().strip() for k in note['entity_keys'] if k.strip()}
        candidates = set().union(*(prior[k] for k in entities))
        scores = vectors[:pos] @ vectors[pos]
        ranked = sorted(candidates,key=lambda i:(-float(scores[i]),notes[i]['memory_id']))
        for rule,threshold in RULES.items():
            chosen = [i for i in ranked if float(scores[i])>=threshold][:EARLIER_NEIGHBORS]
            for earlier in chosen:
                lo,hi = sorted((notes[earlier]['memory_id'],note['memory_id']))
                graphs[rule].append(dict(node_lo=lo,node_hi=hi,relation_type='same_entity',semantic_score=0.9))
        for key in entities:
            prior[key].add(pos)
    return graphs


def compare(ns, snapshot, checksum, examples):
    if digest(snapshot)!=checksum:
        raise ValueError('Frozen dialogue snapshot changed')
    rows = []
    with Store(snapshot) as source, Store(':memory:') as trial:
        source.conn.backup(trial.conn)
        rid = ns+'__compact_paired'
        cfg = Config(**trial.get_run(rid)['config'])
        if cfg.budget_tokens!=2000:
            raise ValueError('Unexpected original retrieval budget')
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        notes = [n for n in trial.list_nodes(ns) if n['index_status']!='rejected']
        graphs = rule_edges(notes,encoder)
        graphs.update(vector=[],generated=trial.list_semantic_edges(ns))
        engines = {arm:Retriever(Graph(trial,ns,edges),encoder,cfg) for arm,edges in graphs.items()}
        frozen = trial.state_hash(ns,rid)
        for question, labels, expected, qid in examples:
            contexts = {arm:engine.retrieve(rid,question) for arm,engine in engines.items()}
            if contexts['vector']['source_ids']!=expected:
                raise ValueError('The edge-free control did not reproduce the established result')
            gold = set(labels)
            arms = {arm:dict(sources=r['source_ids'],context_hash=r['context_hash'],tokens=r['context_tokens'],
                             recall=len(set(r['source_ids'])&gold)/len(gold) if gold else None,
                             complete=gold<=set(r['source_ids']) if gold else None)
                    for arm,r in contexts.items()}
            rows.append(dict(id=qid,question=question,labels=labels,arms=arms))
        if trial.state_hash(ns,rid)!=frozen or any(not x['cached'] for x in cache.log):
            raise ValueError('The offline replay requested inference or altered the memory')
    if digest(snapshot)!=checksum:
        raise ValueError('The original snapshot was modified')
    annotated = [x for x in rows if x['labels']]
    info = {arm:dict(edges=len(graphs[arm]),recall=100*mean(r['arms'][arm]['recall'] for r in annotated),
                     complete=100*mean(r['arms'][arm]['complete'] for r in annotated),
                     same_generated_contexts=sum(r['arms'][arm]['context_hash']==r['arms']['generated']['context_hash']
                                                 for r in rows))
            for arm in ARMS}
    return dict(questions=len(rows),annotated=len(annotated),arms=info),rows


def experiment(root, out):
    baseline = root/'evidence_budget_trial/summary.json'
    prior = read_json(baseline)
    meta49 = root/'note_metadata_replication_49/recall.json'
    meta42 = root/'note_metadata_replication_42/recall.json'
    existing = list(inputs(prior,meta49,root/'official_replication_49'))
    final = list(inputs(prior,meta42,root/'official_replication_42'))[-1]
    plan = dict(code_sha256=digest(Path(__file__)),input_sha256={f.parent.name:digest(f) for f in (baseline,meta49,meta42)},
                snapshot_sha256={ns:checksum for ns,_,checksum,_ in [*existing,final]},
                arms=list(ARMS),rule_thresholds=RULES,max_earlier_neighbors=EARLIER_NEIGHBORS,budget=2000,
                hypothesis='Exact matching of existing entity keys can replace additional link-generation calls '
                           'while preserving some annotated source recall.',
                primary='Evidence recall and complete evidence sets in the previously registered retrieval samples.',
                scope='Metadata and vectors are reused, including their construction costs. '
                      'The rule graphs add zero generation requests for links.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The entity graph protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    results = {}
    for group in [*existing,final]:
        ns = group[0]
        summary,rows = compare(*group)
        results[ns] = dict(summary=summary,cases=rows)
        print(ns,summary,flush=True)
    write_json(out/'recall.json',dict(protocol=plan,dialogues=results,model_requests=0))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=ROOT/'runs')
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    experiment(args.runs,args.output)
