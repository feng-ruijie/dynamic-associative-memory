"""Test feedback-conditioned retrieval on distinct questions about stored conversations."""
import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from associative_memory.budget import tokenizer_fingerprint
from associative_memory.cli import read_json, write_json
from associative_memory.config import Config
from associative_memory.embedding import representation
from associative_memory.fresh_question_trial import normalize
from associative_memory.official_pilot import SOURCE, digest
from associative_memory.official_pilot_report import author_scorer
from associative_memory.official_replication import raw_history
from associative_memory.retrieval import Retriever
from associative_memory.store import Store
from scripts.confirmed_history_trial import EMBED_SHA, PROMPT, THRESHOLDS, calibrate, get_encoder
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash


DIALOGUES = ('conv-26', 'conv-42', 'conv-49', 'conv-50')
STRATA = ('same_source', 'same_session', 'unrelated')
ARMS = ('static', 'adapted', 'shuffled')
SOURCE_SHA = '79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4'
SEED = 20261208171
STRENGTH = .35
MATCHES = 2
BATCH = 8


def register(inputs, out):
    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError('LoCoMo dataset differs from the registered source')
    previous = read_json(inputs/'protocol.json')
    if previous['source_sha256'] != SOURCE_SHA:
        raise ValueError('Earlier feedback used a different source')
    corpus = {s['sample_id']: s for s in read_json(SOURCE)}
    groups = {}
    for name in DIALOGUES:
        old = previous['dialogues'].get(name, {})
        benchmark = Path(f'benchmarks/locomo/{name}.json')
        original_questions = read_json(benchmark)['questions'] if benchmark.is_file() else []
        qa = corpus[name]['qa']
        session = {r['interaction_id']: r['session_id'] for r in raw_history(corpus[name])['namespaces'][0]['raw_interactions']}
        eligible = {i for i, q in enumerate(qa) if q['category'] in (1, 2, 4) and q.get('answer') is not None
                    and q.get('evidence') and set(q['evidence']) <= set(session)}
        support = sorted(eligible.intersection(old.get('support', original_questions)))
        excluded = set(original_questions) | set(support) | {r['index'] for r in old.get('cases', [])}
        known = {source for i in support for source in qa[i]['evidence']}
        touched_sessions = {session[source] for source in known}
        used_text = {normalize(qa[i]['question']) for i in excluded}
        pools = {group: [] for group in STRATA}
        for i in sorted(eligible - excluded):
            question = qa[i]
            key = normalize(question['question'])
            if key in used_text:
                continue
            used_text.add(key)
            evidence = set(question['evidence'])
            relation = 'same_source' if known & evidence else 'same_session' if any(
                session[source] in touched_sessions for source in evidence) else 'unrelated'
            pools[relation].append(i)
        rng = Random(f'{SEED}:{name}')
        cases = [dict(index=i, relation=group) for group, pool in pools.items()
                 for i in rng.sample(pool, min(5, len(pool)))]
        if not support or not all(any(c['relation'] == group for c in cases) for group in STRATA):
            raise ValueError(f'Missing evidence feedback or a test group for {name}')
        groups[name] = dict(support=support, excluded=sorted(excluded), cases=cases)
    plan = dict(source_sha256=SOURCE_SHA, code_sha256=file_hash(Path(__file__)), seed=SEED, dialogues=groups,
                previous_sha256=file_hash(inputs/'protocol.json'), embed_sha256=EMBED_SHA,
                reader_revision=MODEL_REVISION, reader_weights=list(SHARD_HASHES), reader_prompt=PROMPT,
                precision='BF16', arms=list(ARMS), batch_size=BATCH, strength=STRENGTH, matches=MATCHES,
                threshold_grid=list(THRESHOLDS),
                scope='Simulate earlier user confirmation by revealing only support evidence IDs. '
                      'All methods use the same previously frozen dialogue graph and normal retriever. '
                      'Adapted queries use the direction from a similar support request to its confirmed evidence. '
                      'The shuffled control applies the same direction strength and gate with reassigned support evidence. '
                      'Evaluation questions are disjoint from prior benchmark and feedback questions. Their labels are '
                      'used only for sampling relation groups and scoring. The complete past dialogue is available to all arms.')
    out.mkdir(parents=True, exist_ok=True)
    path = out/'protocol.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('The feedback comparison changed after registration')
    write_json(path, plan)
    print('Registered tests:', {key: len(value['cases']) for key, value in groups.items()}, flush=True)
    return plan, corpus


class QueryEncoder:
    """Reuse the document encoder and substitute the current query vector only."""
    def __init__(self, encoder):
        self.encoder = encoder
        self.model_id = encoder.model_id
        self.query = None
        self.vector = None

    def encode(self, text):
        return self.vector if text == self.query else self.encoder.encode(text)

    def encode_many(self, texts):
        return self.encoder.encode_many(texts)


def unit(vector):
    scale = np.linalg.norm(vector)
    return vector/scale if scale else vector


def snapshot(name):
    if name == 'conv-50':
        file = Path('runs/scnet-feedback-ablation/input/full.sqlite')
        prior = read_json(Path('runs/scnet-feedback-ablation/protocol.json'))
        if prior.get('snapshot_sha256') and file_hash(file) != prior['snapshot_sha256']:
            raise ValueError('The original cold dialogue graph has changed')
        return file, 'conv-50__cold_pair', None
    file = Path(f'runs/scnet-probe/{name}/our_build.sqlite')
    fingerprint = read_json(Path(f'benchmarks/reproduction/{name}/memory_graph.json'))['state_sha256']
    return file, name + '__compact_paired', fingerprint


def retrieval(plan, corpus, out, encoder):
    all_rows = []
    graph_proofs = {}
    fingerprint = tokenizer_fingerprint()
    encoded = QueryEncoder(encoder)
    for name, group in plan['dialogues'].items():
        qa = corpus[name]['qa']
        path, original_id, expected_hash = snapshot(name)
        if not path.is_file():
            raise FileNotFoundError(path)
        with Store(path) as published, Store(':memory:') as store:
            published.conn.backup(store.conn)
            original_hash = store.state_hash(name, original_id)
            if expected_hash is not None and original_hash != expected_hash:
                raise ValueError('Retrieved graph differs from the frozen comparison')
            config = replace(Config(**store.get_run(original_id)['config']), embedding_digest=EMBED_SHA)
            if config.tokenizer_sha256 != fingerprint:
                raise ValueError('Evidence tokenizer has changed')
            graph_proofs[name] = dict(input_sha256=file_hash(path), original_state=original_hash, config=config.to_dict())
            run_id = name+'__query_feedback'
            store.create_run(run_id, name, 'static', config.to_dict())
            before = store.state_hash(name, run_id)
            engine = Retriever(store, encoded, config)
            raw = {r['interaction_id']: r for r in store.list_raw(name)}
            encoder.encode_many([representation(node) for node in store.list_nodes(name)])
            support = group['support']
            labels = {i: set(qa[i]['evidence']) for i in support}
            known_vectors = {i: unit(np.asarray(encoder.encode(qa[i]['question']), dtype=float)) for i in support}
            signal = {i: unit(encoder.encode_many([raw[sid]['content'] for sid in sorted(labels[i])]).mean(axis=0))
                      for i in support}
            gate = calibrate(support, known_vectors, labels)
            rotation = Random(f'{SEED}:{name}:shuffle').randrange(1, len(support))
            placebo = dict(zip(support, support[rotation:]+support[:rotation], strict=True))
            graph_proofs[name]['gate'] = gate
            for case in group['cases']:
                q = qa[case['index']]
                question = q['question']
                base = unit(np.asarray(encoder.encode(question), dtype=float))
                scores = {i: float(known_vectors[i] @ base) for i in support}
                matched = [i for i in sorted(support, key=lambda i: (-scores[i], i))[:MATCHES]
                           if scores[i] >= gate['threshold']]
                encoded.query, encoded.vector = question, base
                original = engine.retrieve(run_id, question)
                results = {'static': dict(sources=original['source_ids'], context=original['context'])}
                for arm in ARMS[1:]:
                    if matched:
                        move = np.mean([signal[i if arm == 'adapted' else placebo[i]] - known_vectors[i]
                                        for i in matched], axis=0)
                        encoded.vector = unit(base+STRENGTH*move)
                        adapted = engine.retrieve(run_id, question)
                        results[arm] = dict(sources=adapted['source_ids'], context=adapted['context'])
                    else:
                        results[arm] = results['static']
                all_rows.append(dict(namespace=name, **case, category=q['category'], question=question,
                                     expected=str(q['answer']), gold=q['evidence'], matches=matched, arms=results))
            if store.state_hash(name, run_id) != before:
                raise ValueError('Feedback evaluation mutated the retrieval state')
        print(name, 'paired retrieval complete', flush=True)
    write_json(out/'retrieval.json', dict(protocol=plan, graphs=graph_proofs, cases=all_rows,
                                         summary=summarize(all_rows, scored=False)))
    print(summarize(all_rows, scored=False), flush=True)


def summarize(rows, scored):
    groups = {'all': rows, 'matched': [r for r in rows if r['matches']]}
    groups.update({name: [r for r in rows if r['relation'] == name] for name in STRATA})
    output = {}
    for name, cases in groups.items():
        if not cases:
            continue
        summary = dict(n=len(cases), matched=sum(bool(r['matches']) for r in cases), arms={})
        static = [r['arms']['static'] for r in cases]
        for arm in ARMS:
            views = [r['arms'][arm] for r in cases]
            hits = [len(set(r['gold']) & set(view['sources'])) for r, view in zip(cases, views, strict=True)]
            item = dict(recall=100*mean(h/len(r['gold']) for r, h in zip(cases, hits, strict=True)),
                        any_evidence=sum(h>0 for h in hits),
                        context_changes=sum(view['context'] != base['context'] for view, base in zip(views, static, strict=True)))
            if scored:
                d = [view['f1']-base['f1'] for view, base in zip(views, static, strict=True)]
                item.update(f1=100*mean(view['f1'] for view in views), delta_f1=100*mean(d),
                            better=sum(x>1e-12 for x in d), worse=sum(x<-1e-12 for x in d))
            summary['arms'][arm] = item
        output[name] = summary
    return output


def score_answers(plan, out, model_dir):
    prepared = read_json(out/'retrieval.json')
    if prepared['protocol'] != plan:
        raise ValueError('The prepared retrieval differs from the registration')
    rows = prepared['cases']
    model = DcuModel(model_dir, out/'receipts')
    prompts = [r['arms'][arm]['context']+'\nQuestion: '+r['question'] for r in rows for arm in ARMS]
    answers = iter(model.generate_many(PROMPT, prompts, 64, BATCH))
    qa_class, score = author_scorer()
    for row in rows:
        q = qa_class(question=row['question'], answer=row['expected'], category=row['category'], evidence=row['gold'])
        for arm in ARMS:
            answer = next(answers)
            row['arms'][arm].update(answer=answer, f1=score(answer, q, False)[1]['f1'])
    summary = summarize(rows, scored=True)
    write_json(out/'answers.json', dict(protocol=plan, retrieval_sha256=file_hash(out/'retrieval.json'),
               summary=summary, cases=[dict(**{key: value for key, value in r.items() if key != 'arms'},
                    arms={arm: dict(answer=r['arms'][arm]['answer'], f1=r['arms'][arm]['f1'],
                                    sources=r['arms'][arm]['sources'],
                                    context_hash=sha256(r['arms'][arm]['context'].encode()).hexdigest())
                          for arm in ARMS}) for r in rows], generated=model.fresh, batches=model.fresh_batches))
    print(summary, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('register', 'retrieve', 'answer'))
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--encoder', type=Path)
    p.add_argument('--model-dir', type=Path)
    args = p.parse_args()
    spec, samples = register(args.inputs, args.output)
    if args.phase == 'retrieve':
        if not args.encoder:
            p.error('retrieve requires --encoder')
        retrieval(spec, samples, args.output, get_encoder(args.encoder))
    if args.phase == 'answer':
        if not args.model_dir:
            p.error('answer requires --model-dir')
        score_answers(spec, args.output, args.model_dir)
