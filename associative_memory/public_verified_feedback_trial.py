"""Isolate which selected memories receive feedback on completed public dialogue runs."""
import argparse
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from .budget import count_tokens
from .cli import read_json, write_json
from .config import Config
from .model_cache import ROOT, SemanticEncoder
from .official_pilot import SOURCE
from .public_usage_replay import ORDERS, SEED, fixtures
from .retrieval import Retriever, build_context
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache
from .usage_study import FrozenEdges


ARMS = ('top_matched', 'support_annotations')
CAP = 2


def update_event(store, rid, config, note_by_id, raw, item, selected):
    context, sources = build_context([note_by_id[mid] for mid in selected], raw, layout=config.evidence_layout)
    return store.record_event(rid, dict(event_id=f'q{item["index"]:04}', phase='support', query=item['question'],
                                       selected_ids=selected, candidate_ids=item['shown'], context=context,
                                       source_ids=sources, context_tokens=count_tokens(context,config.tokenizer_sha256)))


def train_pair(store, ns, cfg, notes, raw, history, order):
    learned = {}
    learning = replace(cfg,max_selected_nodes=CAP)
    schedule = history.copy()
    if order == 'shuffle':
        Random(f'{SEED}:{ns}').shuffle(schedule)
    for arm in ARMS:
        rid = f'{ns}__feedback_quality_{order}_{arm}'
        store.create_run(rid, ns, 'dynamic', learning.to_dict())
        for item in schedule:
            accepted = update_event(store,rid,learning,notes,raw,item,item[arm])
            if accepted['activated_ids'] != item[arm]:
                raise ValueError('The store applied different feedback than the registered arm')
        learned[arm] = store.list_usage_edges(rid)
    comparable = sum(len(item[ARMS[0]])==len(item[ARMS[1]]) for item in schedule)
    if comparable!=len(schedule):
        raise ValueError('Feedback count was not matched')
    return learned


def dialogue(folder, protocol, qa, history, test):
    snapshot = folder/'memory.sqlite'
    checksum = digest(snapshot)
    ns = protocol['namespace']
    queries = []
    with Store(snapshot) as source, Store(':memory:') as store:
        source.conn.backup(store.conn)
        baseline_id = ns+'__compact_paired'
        cfg = Config(**store.get_run(baseline_id)['config'])
        if cfg.budget_tokens != 2000 or cfg.max_selected_nodes != 40:
            raise ValueError('The 2000-token retrieval profile changed')
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        engine = Retriever(store,encoder,cfg)
        notes = {n['memory_id']:n for n in store.list_nodes(ns)}
        raw = {r['interaction_id']:r for r in store.list_raw(ns)}
        templates = []
        for i in history:
            q = qa[i]
            returned = engine.retrieve(baseline_id,q['question'])
            shown = returned['selected_ids']
            citations = set(q.get('evidence') or [])
            valid = bool(citations) and citations <= set(raw)
            verified = [mid for mid in shown if valid and set(notes[mid]['source_ids']) <= citations][:CAP]
            templates.append(dict(index=i, question=q['question'], shown=shown, validated_labels=valid,
                                  top_matched=shown[:len(verified)], support_annotations=verified))
        traces = {order:train_pair(store,ns,cfg,notes,raw,templates,order) for order in ORDERS}
        rid = ns+'__feedback_quality_eval'
        store.create_run(rid,ns,'dynamic',cfg.to_dict())
        frozen = store.state_hash(ns,rid)
        retrievers = {(order,arm):Retriever(FrozenEdges(store,rid,weights),encoder,cfg)
                      for order,arms in traces.items() for arm,weights in arms.items()}
        for i in test:
            question = qa[i]['question']
            static = engine.retrieve(baseline_id,question)
            if static['context_hash'] != engine.retrieve(rid,question)['context_hash']:
                raise ValueError('Empty-history retrieval differs from static retrieval')
            retrieved = {}
            for order in ORDERS:
                retrieved[order] = {}
                for arm in ARMS:
                    row = retrievers[order,arm].retrieve(rid,question)
                    if row['context_tokens']>cfg.budget_tokens:
                        raise ValueError('Feedback exceeded the fixed context budget')
                    retrieved[order][arm] = dict(sources=row['source_ids'],tokens=row['context_tokens'])
            queries.append(dict(index=i,question=question,static=dict(sources=static['source_ids'],
                                tokens=static['context_tokens']),retrieved=retrieved))
        if store.state_hash(ns,rid)!=frozen:
            raise ValueError('Evaluation queries changed the frozen state')
    if digest(snapshot)!=checksum or any(not r['cached'] for r in cache.log):
        raise ValueError('The original snapshot changed or a model request was made')
    # The held-out labels are read only after every feedback update and retrieval is done.
    for row in queries:
        gold = set(qa[row['index']].get('evidence') or [])
        gold = gold if gold <= set(raw) else set()
        row['gold'] = sorted(gold)
        arm_results = [arm for order in row['retrieved'].values() for arm in order.values()]
        for measure in (row['static'],*arm_results):
            visible = set(measure['sources'])
            measure.update(recall=len(gold&visible)/len(gold) if gold else None,
                           complete=gold<=visible if gold else None)
    return templates,traces,queries


def summarize(templates, traces, queries):
    measurements = [r for r in queries if r['gold']]
    per_order = {}
    for order in ORDERS:
        per_order[order] = {}
        for arm in ARMS:
            values = [r['retrieved'][order][arm] for r in measurements]
            per_order[order][arm] = dict(recall=100*mean(r['recall'] for r in values),
                                        complete=100*mean(r['complete'] for r in values),
                                        usage_edges=len(traces[order][arm]),
                                        changed=sum(r['static']['sources']!=r['retrieved'][order][arm]['sources']
                                                    for r in queries))
    deltas = np.asarray([mean(r['retrieved'][o][ARMS[1]]['recall']-r['retrieved'][o][ARMS[0]]['recall']
                              for o in ORDERS) for r in measurements])
    draws = np.random.default_rng(42).choice(deltas,(10000,len(deltas)),replace=True).mean(axis=1)
    return dict(questions=len(queries),annotated=len(measurements),support_events=len(templates),
                support_pair_updates=sum(len(r['top_matched'])==2 for r in templates),
                unlike_pair_updates=sum(len(r['top_matched'])==2 and set(r[ARMS[0]])!=set(r[ARMS[1]]) for r in templates),
                static_recall=100*mean(r['static']['recall'] for r in measurements),per_order=per_order,
                verified_minus_matched_points=100*float(deltas.mean()),
                within_dialogue_question_interval=[100*float(v) for v in np.quantile(draws,[.025,.975])])


def experiment(root, out):
    groups = list(fixtures(root))
    plan = dict(code_sha256=digest(Path(__file__)),source_sha256=digest(SOURCE),feedback_cap=CAP,
                orders=list(ORDERS),shuffle_seed=SEED,
                inputs={p['namespace']:dict(protocol_sha256=digest(f/'protocol.json'),
                                            snapshot_sha256=digest(f/'memory.sqlite'),support=s,evaluation=t)
                        for f,p,_,s,t in groups},
                hypothesis='Support-annotation-selected pairs retain more later evidence than an equally sized '
                           'selection based on rank alone under an unchanged candidate and context budget.',
                primary='Mean paired gold-source recall difference under both fixed support orders.',
                scope='Diagnostic uses only annotations of earlier support requests to choose notes already '
                      'shown by static retrieval. Both arms have identical update counts per event. Evaluation is read-only.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The support feedback protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    results = {}
    for group in groups:
        ns = group[1]['namespace']
        support,traces,cases = dialogue(*group)
        info = summarize(support,traces,cases)
        results[ns] = dict(summary=info,support=support,cases=cases)
        print(ns,info,flush=True)
    write_json(out/'recall.json',dict(protocol=plan,dialogues=results,model_requests=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.runs,args.output)
