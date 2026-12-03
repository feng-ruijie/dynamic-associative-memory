"""Isolate the local model's content links on the registered cold dialogue."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from .cli import read_json, write_json
from .config import Config
from .model_cache import ROOT, SemanticEncoder
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer
from .retrieval import Retriever
from .screened_graph_cold_holdout import ARMS as GRAPH_ARMS, cache_for
from .seeded_budget_trial import check_reply, payload
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


ARMS = ('no_content_links', *GRAPH_ARMS)


def register(cold, out):
    cold_protocol = cold / 'protocol.json'
    parent = read_json(cold_protocol)
    manifest = read_json(cold / 'retained_notes.json')
    if (digest(SOURCE) != parent['source_sha256']
            or digest(cold / 'retained_notes.sqlite') != manifest['snapshot_sha256']):
        raise ValueError('Corpus or frozen pre-link notes changed')
    plan = dict(code_sha256=digest(Path(__file__)), cold_protocol_sha256=digest(cold_protocol),
                retained_notes_sha256=manifest['snapshot_sha256'], arms=list(ARMS),
                questions=parent['questions'], seeds=parent['decoder_seeds'], budget=parent['config']['budget_tokens'],
                hypothesis='Model-generated content links improve answer F1 enough to justify their cold build cost.',
                primary='Paired F1 difference and cold model-link request count on all registered questions.',
                secondary='Annotated evidence recall and candidate coverage at the same context budget.',
                scope='Only the content edges change. Notes, encoder, direct search, nearby turns, budget and reader '
                      'are held fixed. The dialogue was unused before the parent screening experiment.')
    out.mkdir(parents=True, exist_ok=True)
    fixed = out / 'protocol.json'
    if fixed.exists() and read_json(fixed) != plan:
        raise ValueError('The content-link ablation protocol changed')
    if not fixed.exists():
        write_json(fixed, plan)
    qa = next(sample['qa'] for sample in read_json(SOURCE) if sample['sample_id'] == parent['namespace'])
    return plan, parent, qa


def retrieve(cold, out, plan, parent, qa):
    ns = parent['namespace']
    cfg = Config(**parent['config'])
    encoder = SemanticEncoder(OfflineEmbeddingCache(cfg.embedding_digest))
    snapshots = {'no_content_links': cold / 'retained_notes.sqlite',
                 **{a: cold / (a + '.sqlite') for a in GRAPH_ARMS}}
    fingerprints = {'no_content_links': plan['retained_notes_sha256'],
                    **{a: read_json(cold / (a + '_build.json'))['snapshot_sha256'] for a in GRAPH_ARMS}}
    cases = {i: dict(index=i, category=qa[i]['category'], arms={}) for i in plan['questions']}
    for arm, snapshot in snapshots.items():
        fingerprint = fingerprints[arm]
        if digest(snapshot) != fingerprint:
            raise ValueError('A graph differs from its construction receipt')
        with Store(snapshot) as source, Store(':memory:') as store:
            source.conn.backup(store.conn)
            run = ns + '__cold_pair'
            if arm == 'no_content_links':
                if store.list_semantic_edges(ns):
                    raise ValueError('The pre-link snapshot already has content edges')
                store.create_run(run, ns, 'static', cfg.to_dict())
            retriever = Retriever(store, encoder, cfg)
            notes = {n['memory_id']: n['source_ids'] for n in store.list_nodes(ns)}
            raw_ids = {r['interaction_id'] for r in store.list_raw(ns)}
            state = store.state_hash(ns, run)
            for index, case in cases.items():
                q = qa[index]
                result = retriever.retrieve(run, q['question'])
                gold = set(q.get('evidence') or [])
                gold = gold if gold <= raw_ids else set()
                candidates = {s for row in result['ranked'] for s in notes[row['memory_id']]}
                coverage = len(gold & candidates) / len(gold) if gold else None
                recall = len(gold & set(result['source_ids'])) / len(gold) if gold else None
                case['arms'][arm] = dict(context=result['context'], ids=result['source_ids'],
                                         hash=result['context_hash'], recall=recall, candidate_coverage=coverage,
                                         context_tokens=result['context_tokens'])
            if store.state_hash(ns, run) != state:
                raise ValueError('Retrieval changed the frozen memory state')
        if digest(snapshot) != fingerprint:
            raise ValueError('Retrieval changed the original graph file')
    annotated = [r for r in cases.values() if r['arms']['full']['recall'] is not None]
    summary = {a: dict(recall=100 * mean(r['arms'][a]['recall'] for r in annotated),
                       candidate_coverage=100 * mean(r['arms'][a]['candidate_coverage'] for r in annotated),
                       same_as_full=sum(r['arms'][a]['hash'] == r['arms']['full']['hash'] for r in cases.values()))
               for a in ARMS}
    write_json(out / 'retrieval.json', dict(protocol=plan, snapshots=fingerprints, annotated=len(annotated),
                                           summary=summary, cases=list(cases.values()), new_embedding_requests=0))
    print('Retrieval', summary, flush=True)
    return cases


def generate(cold, out, plan, parent, qa, cases):
    cold_scores = cold / 'scores.json'
    reference = read_json(cold_scores)
    paired = {(r['index'], r['seed']): r for r in reference['cases']}
    expected = {(i, s) for i in plan['questions'] for s in plan['seeds']}
    if (reference['protocol'] != parent or set(paired) != expected
            or len(reference['cases']) != len(expected) or reference['cloud_calls'] != 0):
        raise ValueError('The reference has a different protocol or is incomplete')
    cap = len(plan['questions']) * len(plan['seeds'])
    cache = cache_for(parent, cap, parent['server_context'])
    qa_class, scorer = author_scorer()
    rows = []
    for i, case in cases.items():
        q = qa[i]
        label = qa_class(question=q['question'], answer=q['answer'], category=q['category'], evidence=q['evidence'])
        inputs = case['arms']['no_content_links']
        for seed in plan['seeds']:
            before = paired[i, seed]
            for arm in GRAPH_ARMS:
                old = before['arms'][arm]
                if old['context_hash'] != case['arms'][arm]['hash'] or old['sources'] != case['arms'][arm]['ids']:
                    raise ValueError('A reference answer was generated from a different context')
            request = payload(cache, inputs['context'], q['question'], inputs['ids'], parent['temperature'],
                              2048, seed, parent['config']['tokenizer_sha256'])
            key = dict(backend='ollama_seeded_chat', request=request, model_digest=cache.digests[cache.client.model])
            response = cache.request('cold_no_content_links_reader', key,
                                     lambda: cache.client._request('/api/chat', request))
            value = check_reply(cache, response, inputs['ids'])
            answer = dict(answer=value['answer'], citations=value['source_ids'], sources=inputs['ids'],
                          context_hash=inputs['hash'], receipt=cache.log[-1]['key'],
                          f1=scorer(value['answer'], label, False)[1]['f1'])
            for arm in GRAPH_ARMS:
                old = before['arms'][arm]
                if old['context_hash'] == inputs['hash'] and old != answer:
                    raise ValueError('An identical context and seed failed to reuse the same response')
            rows.append(dict(index=i, seed=seed, category=q['category'], question=q['question'],
                             arms=dict(no_content_links=answer, **before['arms'])))
        print(f'q{i:04}: no-content-link control complete', flush=True)

    summary = {}
    for arm in GRAPH_ARMS:
        rng = np.random.default_rng(42)
        deltas = {i: mean(r['arms'][arm]['f1'] - r['arms']['no_content_links']['f1']
                          for r in rows if r['index'] == i) for i in cases}
        strata = [[deltas[i] for i, r in cases.items() if r['category'] == category]
                  for category in sorted({r['category'] for r in cases.values()})]
        samples = sum(rng.choice(stratum, (10000, len(stratum)), replace=True).sum(axis=1) for stratum in strata)
        summary[arm] = dict(delta_vs_no_content_links=100 * mean(deltas.values()),
                            within_dialogue_interval=[float(x) for x in np.quantile(100 * samples / len(cases), [.025, .975])],
                            per_question_delta=deltas)
    scores = {a: 100 * mean(r['arms'][a]['f1'] for r in rows) for a in ARMS}
    requests = {'no_content_links': 0, **{a: reference['summary']['construction'][a]['link_calls'] for a in GRAPH_ARMS}}
    write_json(out / 'scores.json', dict(protocol=plan, reference_sha256=digest(cold_scores), f1=scores,
                                        comparisons=summary, cold_link_requests=requests, cases=rows,
                                        generation_calls=cache.log, cloud_calls=0))
    print('F1', scores, 'cold link requests', requests, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cold', type=Path, default=ROOT / 'runs/screened_graph_cold_conv50')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--retrieval-only', action='store_true')
    args = parser.parse_args()
    plan, parent, qa = register(args.cold, args.output)
    if args.prepare_only:
        print('Registered', parent['namespace'], len(plan['questions']), 'questions', flush=True)
    else:
        cases = retrieve(args.cold, args.output, plan, parent, qa)
        if not args.retrieval_only:
            generate(args.cold, args.output, plan, parent, qa, cases)
