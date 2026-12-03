"""Separate question-term candidate expansion from term-coverage packing."""
import argparse
from collections import Counter
from dataclasses import replace
from math import log1p
from pathlib import Path
from statistics import mean

from .budget import count_tokens
from .cli import read_json,write_json
from .config import Config
from .embedding import representation
from .evidence import _bm25,_terms
from .excerpt_budget_trial import STOPWORDS
from .model_cache import ROOT,SemanticEncoder
from .public_history_packing_trial import pack
from .public_usage_replay import fixtures
from .retrieval import Retriever,build_context
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


TERMS = 4
NEIGHBORS_PER_TERM = 5
ANCHORS = 2
BONUS = 0.15
ARMS = ('static','global_expand','term_expand','global_coverage','term_coverage')


def coverage_pack(scores, anchors, terms, document_terms, notes, raw, cfg):
    remaining = set(scores)-set(anchors)
    kept = list(anchors)
    uncovered = set(terms)-set().union(*(document_terms[mid] for mid in kept))
    weight_sum = sum(terms.values()) or 1
    _,sources = build_context([notes[mid] for mid in kept],raw,layout=cfg.evidence_layout)
    while remaining and len(kept)<cfg.max_selected_nodes:
        def score(mid):
            return scores[mid]+BONUS*sum(terms[k] for k in sorted(document_terms[mid]&uncovered))/weight_sum
        chosen = min(remaining,key=lambda x:(-score(x),x))
        remaining.remove(chosen)
        proposal = kept+[chosen]
        text,ids = build_context([notes[mid] for mid in proposal],raw,layout=cfg.evidence_layout)
        if len(text.encode('utf-8'))>cfg.budget_bytes or count_tokens(text,cfg.tokenizer_sha256)>cfg.budget_tokens:
            continue
        kept,sources = proposal,ids
        uncovered -= document_terms[chosen]
    return sources


def run(folder, ns, reference):
    snapshot = folder/'memory.sqlite'
    checksum = digest(snapshot)
    output = []
    with Store(snapshot) as source, Store(':memory:') as store:
        source.conn.backup(store.conn)
        rid = ns+'__compact_paired'
        cfg = Config(**store.get_run(rid)['config'])
        if cfg.budget_tokens!=2000:
            raise ValueError('Expected the original evidence budget')
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        engine = Retriever(store,encoder,cfg)
        notes = {n['memory_id']:n for n in store.list_nodes(ns)}
        raw = {s['interaction_id']:s for s in store.list_raw(ns)}
        texts = {mid:representation(n) for mid,n in notes.items()}
        document_terms = {mid:set(_terms(value)) for mid,value in texts.items()}
        appearances = Counter(token for words in document_terms.values() for token in words)
        all_cfg = replace(cfg,direct_k=len(notes))
        wide_id = ns+'__terms_for_scoring'
        store.create_run(wide_id,ns,'static',all_cfg.to_dict())
        fuller = Retriever(store,encoder,all_cfg)
        frozen = store.state_hash(ns,rid)
        for archived in reference['cases']:
            if not archived['gold']:
                continue
            q = archived['question']
            control = engine.retrieve(rid,q)
            if control['source_ids']!=archived['static']['sources']:
                raise ValueError('The original retrieval did not reproduce')
            original = {n['memory_id']:n['score'] for n in control['ranked']}
            all_scores = {n['memory_id']:n['score'] for n in fuller.retrieve(wide_id,q)['ranked']}
            important = {t:log1p((len(notes)-appearances[t]+.5)/(appearances[t]+.5))
                         for t in set(_terms(q))-STOPWORDS if appearances[t]}
            terms = {t:important[t] for t in sorted(important,key=lambda k:(-important[k],k))[:TERMS]}
            term_additions = set()
            for term in terms:
                scores = _bm25(term,texts)
                selectable = (m for m in all_scores if m not in original and scores[m]>0)
                term_additions.update(sorted(selectable,key=lambda m:(-scores[m],-all_scores[m],m))[:NEIGHBORS_PER_TERM])
            wide = sorted(set(all_scores)-set(original),key=lambda m:(-all_scores[m],m))[:len(term_additions)]
            plain = {**{m:all_scores[m] for m in wide},**original}
            lexical = {**{m:all_scores[m] for m in term_additions},**original}
            anchors = control['selected_ids'][:ANCHORS]
            variants = {'static':(original,control['source_ids']),
                        'global_expand':(plain,pack(plain,notes,raw,cfg)),
                        'term_expand':(lexical,pack(lexical,notes,raw,cfg)),
                        'global_coverage':(plain,coverage_pack(plain,anchors,terms,document_terms,notes,raw,cfg)),
                        'term_coverage':(lexical,coverage_pack(lexical,anchors,terms,document_terms,notes,raw,cfg))}
            gold = set(archived['gold'])
            arms = {}
            for arm,(pool,ids) in variants.items():
                visible = {sid for mid in pool for sid in notes[mid]['source_ids']}
                arms[arm] = dict(sources=ids,candidate_recall=len(gold&visible)/len(gold),
                                 recall=len(gold&set(ids))/len(gold),complete=gold<=set(ids))
            output.append(dict(index=archived['index'],question=q,terms=list(terms),gold=sorted(gold),
                               additional_candidates=len(term_additions),arms=arms))
        if store.state_hash(ns,rid)!=frozen or any(not c['cached'] for c in cache.log):
            raise ValueError('The experiment changed the memory or requested inference')
    if digest(snapshot)!=checksum:
        raise ValueError('Original snapshot changed')
    summary = {a:dict(recall=100*mean(r['arms'][a]['recall'] for r in output),
                      candidate_recall=100*mean(r['arms'][a]['candidate_recall'] for r in output),
                      complete=100*mean(r['arms'][a]['complete'] for r in output)) for a in ARMS}
    return summary,output


def experiment(root, previous, out):
    prior = read_json(previous)
    plan = dict(method_sha256=digest(Path(__file__)),feedback_trial_sha256=digest(previous),arms=list(ARMS),
                terms=TERMS,neighbors_per_term=NEIGHBORS_PER_TERM,anchors=ANCHORS,bonus=BONUS,budget=2000,
                hypothesis='Term-specific expansion followed by coverage packing recovers more evidence than '
                           'adding the same number of global candidates or keeping the original retrieval.',
                primary='Per-question annotated source recall. Candidate recall isolates expansion from packing.',
                scope='Uses cached embeddings and previously evaluated questions. The selector uses no annotations.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The question-term protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    results = {}
    for group in fixtures(root):
        folder,spec = group[:2]
        ns = spec['namespace']
        if digest(folder/'memory.sqlite')!=prior['protocol']['inputs'][ns]['snapshot_sha256']:
            raise ValueError('Original retrieval snapshot changed')
        summary, rows = run(folder,ns,prior['dialogues'][ns])
        results[ns]=dict(summary=summary,cases=rows)
        print(ns,summary,flush=True)
    write_json(out/'recall.json',dict(protocol=plan,dialogues=results,model_requests=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--previous',type=Path,default=ROOT/'runs/public_verified_feedback/recall.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.runs,args.previous,args.output)
