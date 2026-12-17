"""Compare confirmed evidence with matched same-session expansion on new LoCoMo questions."""
import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

from associative_memory.budget import count_tokens, tokenizer_fingerprint
from associative_memory.cli import read_json, write_json
from associative_memory.config import Config
from associative_memory.embedding import representation
from associative_memory.fresh_question_trial import normalize
from associative_memory.official_pilot import SOURCE, digest
from associative_memory.official_pilot_report import author_scorer
from associative_memory.official_replication import raw_history
from associative_memory.retrieval import Retriever, build_context
from associative_memory.store import Store
from scripts.confirmed_history_trial import EMBED_SHA, PROMPT, get_encoder
from scripts.feedback_query_trial import DIALOGUES, SOURCE_SHA, STRATA, snapshot
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.natural_update_trial import word_metrics


SEED = 20261208218
ARMS = ('static', 'confirmed', 'neighbor', 'shuffled')
SHORTLIST = 8
BATCH = 8


def register(previous_file, out):
    previous = read_json(previous_file)
    if digest(SOURCE) != SOURCE_SHA or previous['source_sha256'] != SOURCE_SHA:
        raise ValueError('The LoCoMo source differs from the earlier protocol')
    corpus = {sample['sample_id']: sample for sample in read_json(SOURCE)}
    groups = {}
    for name in DIALOGUES:
        prior = previous['dialogues'][name]
        qa = corpus[name]['qa']
        session = {r['interaction_id']: r['session_id'] for r in raw_history(corpus[name])['namespaces'][0]['raw_interactions']}
        feedback = {s for i in prior['support'] for s in qa[i]['evidence']}
        reported = {session[s] for s in feedback}
        excluded = set(prior['excluded']) | set(prior['support']) | {r['index'] for r in prior['cases']}
        seen = {normalize(qa[i]['question']) for i in excluded}
        pools = {group: [] for group in STRATA}
        for i, q in enumerate(qa):
            if (i in excluded or q['category'] not in (1, 2, 4) or q.get('answer') is None
                    or not q.get('evidence') or not set(q['evidence']) <= session.keys()):
                continue
            key = normalize(q['question'])
            if key in seen:
                continue
            seen.add(key)
            related = ('same_source' if feedback.intersection(q['evidence']) else 'same_session'
                       if any(session[s] in reported for s in q['evidence']) else 'unrelated')
            pools[related].append(i)
        rng = Random(f'{SEED}:{name}:test')
        cases = [dict(index=index, relation=kind) for kind, pool in pools.items()
                 for index in rng.sample(pool, min(5, len(pool)))]
        groups[name] = dict(support=prior['support'], cases=cases)
    protocol = dict(source_sha256=SOURCE_SHA, prior_sha256=file_hash(previous_file),
                    code_sha256=file_hash(Path(__file__)), seed=SEED, dialogues=groups, arms=list(ARMS),
                    shortlist=SHORTLIST, batch_size=BATCH, precision='BF16', reader_prompt=PROMPT,
                    model_revision=MODEL_REVISION, weights=list(SHARD_HASHES), embedding_sha256=EMBED_SHA,
                    scope='Earlier question evidence IDs simulate user-confirmed sources. Retrieval uses the same '
                          'frozen graph and budget. From the first eight unused ranked sources whose session '
                          'is already represented in the static context, reserve one confirmed source if present. '
                          'On exactly those cases the neighbor control reserves the highest-ranked candidate '
                          'without using feedback; the shuffled control uses randomly placed confirmations in '
                          'the same sessions, or the neighbor if no shuffled confirmation is shortlisted. '
                          'Published held-out labels are used only for sampling and scoring. Both the original '
                          'author score and punctuation-insensitive token F1 are recorded.')
    out.mkdir(parents=True, exist_ok=True)
    path = out/'protocol.json'
    if path.exists() and read_json(path) != protocol:
        raise ValueError('The session-feedback protocol changed after registration')
    write_json(path, protocol)
    print('Frozen questions:', {name: len(spec['cases']) for name, spec in groups.items()}, flush=True)
    return protocol, corpus


def reserve(candidate, original, records, sources, config):
    selected, context, ids = [], '', []
    order = dict.fromkeys([candidate, *original])
    for node in order:
        proposal = [*selected, records[node]]
        text, next_ids = build_context(proposal, sources, False, config.evidence_layout)
        if (len(text.encode()) <= config.budget_bytes
                and count_tokens(text, config.tokenizer_sha256) <= config.budget_tokens):
            selected, context, ids = proposal, text, next_ids
        if len(selected) == config.max_selected_nodes:
            break
    return dict(context=context, sources=ids)


def get_variants(original, records, raw, config, confirmed, shuffled):
    old = set(original['source_ids'])
    anchors = {raw[s]['session_id'] for s in old}
    shortlist = []
    for row in original['ranked']:
        node = row['memory_id']
        source = records[node]['source_ids'][0]
        if source in old or raw[source]['session_id'] not in anchors:
            continue
        shortlist.append((node, source))
        if len(shortlist) == SHORTLIST:
            break
    positive = next((node for node, source in shortlist if source in confirmed), None)
    base = dict(context=original['context'], sources=original['source_ids'])
    arms = {name: base for name in ARMS}
    selected = {}
    if positive is not None:
        neighbor = shortlist[0][0]
        placebo = next((node for node, source in shortlist if source in shuffled), neighbor)
        for arm, node in [('confirmed', positive), ('neighbor', neighbor), ('shuffled', placebo)]:
            candidate = reserve(node, original['selected_ids'], records, raw, config)
            sid = records[node]['source_ids'][0]
            if sid in candidate['sources']:
                arms[arm] = candidate
                selected[arm] = sid
    return arms, selected, [sid for _, sid in shortlist]


def retrieval(protocol, corpus, out, encoder):
    rows, proofs = [], {}
    token_hash = tokenizer_fingerprint()
    for name, spec in protocol['dialogues'].items():
        qa = corpus[name]['qa']
        path, original_id, expected = snapshot(name)
        with Store(path) as original, Store(':memory:') as store:
            original.conn.backup(store.conn)
            fingerprint = store.state_hash(name, original_id)
            if expected is not None and fingerprint != expected:
                raise ValueError('The retrieval graph changed')
            config = replace(Config(**store.get_run(original_id)['config']), embedding_digest=EMBED_SHA)
            if config.tokenizer_sha256 != token_hash or config.budget_tokens is None:
                raise ValueError('Expected a token-budgeted frozen graph')
            proofs[name] = dict(state_sha256=fingerprint, snapshot_sha256=file_hash(path), config=config.to_dict())
            run_id = name+'__session_feedback'
            store.create_run(run_id, name, 'static', config.to_dict())
            before = store.state_hash(name, run_id)
            raw = {row['interaction_id']: row for row in store.list_raw(name)}
            records = {row['memory_id']: row for row in store.list_nodes(name)}
            if not all(len(row['source_ids']) == 1 for row in records.values()):
                raise ValueError('Expected one source per note')
            encoder.encode_many([representation(row) for row in records.values()])
            confirmed = {s for i in spec['support'] for s in qa[i]['evidence']}
            sessions = {}
            for sid, row in raw.items():
                sessions.setdefault(row['session_id'], []).append(sid)
            rng = Random(f'{SEED}:{name}:placebo')
            shuffled = {s for group in sessions.values()
                        for s in rng.sample(sorted(group), len(confirmed.intersection(group)))}
            engine = Retriever(store, encoder, config)
            for case in spec['cases']:
                q = qa[case['index']]
                result = engine.retrieve(run_id, q['question'])
                arms, selected, shortlist = get_variants(result, records, raw, config, confirmed, shuffled)
                rows.append(dict(namespace=name, **case, question=q['question'], reference=str(q['answer']),
                                 category=q['category'], gold=q['evidence'], arms=arms,
                                 additions=selected, shortlist=shortlist))
            if store.state_hash(name, run_id) != before:
                raise ValueError('Evaluation modified the retrieval graph')
        print(name, 'retrieved', len(spec['cases']), 'questions', flush=True)
    summary = summarize(rows, scored=False)
    write_json(out/'retrieval.json', dict(protocol=protocol, proofs=proofs, cases=rows, summary=summary))
    print(summary, flush=True)


def summarize(rows, scored=True):
    groups = dict(all=rows, applied=[r for r in rows if 'confirmed' in r['additions']])
    groups.update({kind: [r for r in rows if r['relation'] == kind] for kind in STRATA})
    summaries = {}
    for kind, subset in groups.items():
        if not subset:
            continue
        results = {}
        for arm in ARMS:
            views = [r['arms'][arm] for r in subset]
            baseline = [r['arms']['static'] for r in subset]
            hits = [len(set(r['gold']) & set(a['sources'])) for r, a in zip(subset, views, strict=True)]
            view = dict(recall=100*mean(h/len(r['gold']) for h, r in zip(hits, subset, strict=True)),
                        any_evidence=sum(h>0 for h in hits), context_changes=sum(a['context'] != b['context']
                                                                               for a,b in zip(views,baseline,strict=True)))
            if scored:
                deltas = [a['word_f1']-b['word_f1'] for a,b in zip(views,baseline,strict=True)]
                view.update(f1=100*mean(a['f1'] for a in views), word_f1=100*mean(a['word_f1'] for a in views),
                            better=sum(x>1e-12 for x in deltas), worse=sum(x<-1e-12 for x in deltas))
            results[arm] = view
        summaries[kind] = dict(n=len(subset), arms=results)
    return summaries


def answer(protocol, out, model_dir):
    prepared = read_json(out/'retrieval.json')
    if protocol != prepared['protocol']:
        raise ValueError('Frozen retrieval protocol differs')
    rows = prepared['cases']
    model = DcuModel(model_dir, out/'receipts')
    prompts = [r['arms'][arm]['context']+'\nQuestion: '+r['question'] for r in rows for arm in ARMS]
    responses = iter(model.generate_many(PROMPT, prompts, 64, BATCH))
    qa_type, score = author_scorer()
    for row in rows:
        label = qa_type(question=row['question'], answer=row['reference'], evidence=row['gold'], category=row['category'])
        for arm in ARMS:
            output = next(responses)
            row['arms'][arm].update(answer=output, f1=score(output, label, False)[1]['f1'],
                                    word_f1=word_metrics(output, row['reference'])[0])
    summary = summarize(rows)
    for row in rows:
        for result in row['arms'].values():
            result['context_hash'] = sha256(result.pop('context').encode()).hexdigest()
    write_json(out/'answers.json', dict(protocol=protocol, proofs=prepared['proofs'], summary=summary, cases=rows,
                                       generated=model.fresh, batches=model.fresh_batches))
    print(summary, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('register', 'retrieve', 'answer'))
    p.add_argument('--previous', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--encoder', type=Path)
    p.add_argument('--model-dir', type=Path)
    args = p.parse_args()
    spec, samples = register(args.previous, args.output)
    if args.phase == 'retrieve':
        if args.encoder is None:
            p.error('retrieve requires --encoder')
        retrieval(spec, samples, args.output, get_encoder(args.encoder))
    elif args.phase == 'answer':
        if args.model_dir is None:
            p.error('answer requires --model-dir')
        answer(spec, args.output, args.model_dir)
