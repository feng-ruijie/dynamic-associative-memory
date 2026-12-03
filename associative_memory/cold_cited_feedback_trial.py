"""Test feedback from actual cited passages on disjoint cold-dialogue questions."""
import argparse
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import mean

from .cli import read_json, write_json
from .config import Config
from .fresh_question_trial import normalize
from .model_cache import ROOT, SemanticEncoder
from .official_pilot import SOURCE
from .public_verified_feedback_trial import CAP, update_event
from .reader import is_refusal
from .retrieval import Retriever
from .screened_graph_cold_holdout import cache_for
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache
from .usage_study import FrozenEdges


SAMPLE_SEED = 2026120161
ARMS = ('static', 'rank_matched', 'cited_feedback')


def register(cold, out):
    base_file = cold / 'scores.json'
    base = read_json(base_file)
    parent = read_json(cold / 'protocol.json')
    ns = parent['namespace']
    snapshot = cold / 'full.sqlite'
    checksum = digest(snapshot)
    if (base['protocol'] != parent or digest(SOURCE) != parent['source_sha256']
            or checksum != read_json(cold / 'full_build.json')['snapshot_sha256']):
        raise ValueError('Cold answer receipts or the frozen graph differ')
    qa = next(d['qa'] for d in read_json(SOURCE) if d['sample_id'] == ns)
    support = parent['questions']
    topics = {normalize(qa[i]['question']) for i in support}
    rng = Random(SAMPLE_SEED)
    holdout = []
    for category in (1, 2, 4):
        candidates = []
        for i, q in enumerate(qa):
            key = normalize(q['question'])
            if q['category'] == category and key not in topics:
                candidates.append(i)
                topics.add(key)
        holdout.extend(rng.sample(candidates, 8))
    plan = dict(code_sha256=digest(Path(__file__)), cold_scores_sha256=digest(base_file),
                source_sha256=parent['source_sha256'], snapshot_sha256=checksum, namespace=ns,
                support=support, support_decoder_seed=parent['decoder_seeds'][0], holdout=sorted(holdout),
                sample_seed=SAMPLE_SEED, arms=list(ARMS), pair_cap=CAP, budget=parent['config']['budget_tokens'],
                hypothesis='Actual cited turns provide more useful feedback edges than equally many top-ranked turns.',
                primary='Paired annotated source recall under a shared evidence budget on 24 disjoint questions.',
                secondary='Changes in candidate coverage and context and the number of matched updates.',
                scope='Support is a fixed simulated request sequence. Only earlier reader citations select feedback; '
                      'no reference evidence or answers are used to train edges.')
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'protocol.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('The cited-feedback protocol changed')
    if not path.exists():
        write_json(path, plan)
    entries = {r['index']: r['arms']['full'] for r in base['cases'] if r['seed'] == plan['support_decoder_seed']}
    if set(entries) != set(support):
        raise ValueError('The support answer archive is incomplete')
    return plan, parent, qa, snapshot, entries


def experiment(cold, out):
    plan, parent, qa, snapshot, entries = register(cold, out)
    ns = plan['namespace']
    cfg = Config(**parent['config'])
    fresh = cache_for(parent, len(plan['holdout']))
    vectorizer = SemanticEncoder(fresh)
    for i in plan['holdout']:
        vectorizer.encode(qa[i]['question'])
    print(ns, len(plan['holdout']), 'holdout queries embedded', flush=True)

    offline = OfflineEmbeddingCache(cfg.embedding_digest)
    encoder = SemanticEncoder(offline)
    templates, rows = [], []
    with Store(snapshot) as source, Store(':memory:') as store:
        source.conn.backup(store.conn)
        raw = {r['interaction_id']: r for r in store.list_raw(ns)}
        notes = {n['memory_id']: n for n in store.list_nodes(ns)}
        base_run = ns + '__cold_pair'
        engine = Retriever(store, encoder, cfg)
        learning = replace(cfg, max_selected_nodes=CAP)
        runs = {a: ns + '__' + a for a in ARMS[1:]}
        for run in runs.values():
            store.create_run(run, ns, 'dynamic', learning.to_dict())
        for i in plan['support']:
            question = qa[i]['question']
            expected = entries[i]
            original = engine.retrieve(base_run, question)
            if (original['context_hash'] != expected['context_hash'] or original['source_ids'] != expected['sources']
                    or not set(expected['citations']) <= set(expected['sources'])):
                raise ValueError('The support citations do not match the frozen answer input')
            cited = set(expected['citations']) if not is_refusal(expected['answer']) else set()
            shown = original['selected_ids']
            selected = [m for m in shown if set(notes[m]['source_ids']) <= cited][:CAP]
            item = dict(index=i, question=question, shown=shown, cited=sorted(cited),
                        cited_feedback=selected, rank_matched=shown[:len(selected)], receipt=expected['receipt'])
            for arm, run in runs.items():
                event = update_event(store, run, learning, notes, raw, item, item[arm])
                if event['activated_ids'] != item[arm]:
                    raise ValueError('The matched feedback update did not apply')
            templates.append(item)
        edges = {a: store.list_usage_edges(run, effective=True) for a, run in runs.items()}
        evaluation = ns + '__cited_holdout'
        store.create_run(evaluation, ns, 'dynamic', cfg.to_dict())
        state = store.state_hash(ns, evaluation)
        ranking = {a: Retriever(FrozenEdges(store, evaluation, learned), encoder, cfg) for a, learned in edges.items()}
        for i in plan['holdout']:
            question = qa[i]['question']
            base = engine.retrieve(base_run, question)
            if base['context_hash'] != engine.retrieve(evaluation, question)['context_hash']:
                raise ValueError('Empty-history retrieval differs from its static control')
            results = dict(static=base, **{a: retriever.retrieve(evaluation, question) for a, retriever in ranking.items()})
            values = {}
            for arm, r in results.items():
                candidates = {s for entry in r['ranked'] for s in notes[entry['memory_id']]['source_ids']}
                values[arm] = dict(sources=r['source_ids'], context_hash=r['context_hash'],
                                   context_tokens=r['context_tokens'], candidates=sorted(candidates))
            rows.append(dict(index=i, question=question, arms=values))
        if store.state_hash(ns, evaluation) != state:
            raise ValueError('The held-out retrieval modified the feedback state')
    if digest(snapshot) != plan['snapshot_sha256'] or any(not r['cached'] for r in offline.log):
        raise ValueError('Replay changed the base memory or requested inference')

    for row in rows:
        annotated = set(qa[row['index']].get('evidence') or [])
        gold = annotated if annotated <= set(raw) else set()
        row['gold'] = sorted(gold)
        for value in row['arms'].values():
            value['recall'] = len(gold & set(value['sources'])) / len(gold) if gold else None
            value['coverage'] = len(gold & set(value['candidates'])) / len(gold) if gold else None
    labeled = [r for r in rows if r['gold']]
    summary = {arm: dict(recall=100 * mean(r['arms'][arm]['recall'] for r in labeled),
                         candidate_coverage=100 * mean(r['arms'][arm]['coverage'] for r in labeled),
                         changed=sum(r['arms'][arm]['context_hash'] != r['arms']['static']['context_hash'] for r in rows))
               for arm in ARMS}
    summary.update(questions=len(rows), annotated=len(labeled), pair_updates=sum(len(t['cited_feedback']) == CAP
                   for t in templates), edges={arm: len(values) for arm, values in edges.items()})
    write_json(out / 'recall.json', dict(protocol=plan, summary=summary, support=templates, cases=rows,
                                        query_embedding_calls=fresh.log, replay_model_requests=0, cloud_calls=0))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cold', type=Path, default=ROOT / 'runs/screened_graph_cold_conv50')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    experiment(args.cold, args.output)
