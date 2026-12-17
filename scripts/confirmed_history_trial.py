"""Recover confirmed evidence by matching a new request against earlier requests."""
import argparse
from collections import Counter
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from random import Random
from statistics import mean

from associative_memory.budget import count_tokens, tokenizer_fingerprint
from associative_memory.cli import read_json, write_json
from associative_memory.config import Config
from associative_memory.embedding import representation
from associative_memory.evidence import source_context
from associative_memory.fresh_question_trial import normalize
from associative_memory.official_pilot import SOURCE, digest
from associative_memory.official_pilot_report import author_scorer
from associative_memory.official_replication import raw_history
from associative_memory.retrieval import Retriever
from associative_memory.store import Store
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES


DIALOGUES = ('conv-42', 'conv-49', 'conv-50')
ARMS = ('static', 'confirmed_history', 'next_ranked', 'distant_history')
SEED = 20261207112
THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
EMBED_SHA = '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd'
PROMPT = ('Answer the question from the conversation excerpts. Match speaker, date and event. '
          'For dates use the most precise supported answer. For lists include all supported items. '
          'Output only the answer text. If the evidence is insufficient, answer Unknown.')


def register(inputs, out):
    excluded = read_json(inputs / 'excluded.json')
    corpus = {s['sample_id']: s for s in read_json(SOURCE)}
    specs = {}
    sampler_sizes = ((1, 3), (2, 2), (4, 3))
    for name in DIALOGUES:
        early_file = inputs / 'cold_protocol.json' if name == 'conv-50' else Path(f'benchmarks/locomo/{name}.json')
        earliest = read_json(early_file)
        if digest(SOURCE) != earliest['source_sha256']:
            raise ValueError('The pinned corpus differs from the source benchmark')
        raw = raw_history(corpus[name])['namespaces'][0]['raw_interactions']
        known = {r['interaction_id'] for r in raw}
        qa = corpus[name]['qa']
        eligible = [i for i, q in enumerate(qa) if q['category'] in (1, 2, 4) and q.get('evidence')
                    and set(q['evidence']) <= known and q.get('answer') is not None]
        used = set(excluded[name]) | set(earliest['questions'])
        support = [i for i in earliest['questions'] if i in eligible]
        rng = Random(f'{SEED}:{name}')
        support.extend(rng.sample([i for i in eligible if i not in used], 16))
        support_sources = {s for i in support for s in qa[i]['evidence']}
        seen = {normalize(qa[i]['question']) for i in used | set(support)}
        pools = {(related, cat): [] for related in (False, True) for cat in (1, 2, 4)}
        for i in eligible:
            q = qa[i]
            key = normalize(q['question'])
            if key in seen:
                continue
            seen.add(key)
            pools[bool(set(q['evidence']) & support_sources), q['category']].append(i)
        cases = []
        sizes = ((4, 6),) if name == 'conv-50' else sampler_sizes
        for category, count in sizes:
            for related in (True, False):
                cases.extend(dict(index=i, related=related, category=category)
                             for i in rng.sample(pools[related, category], count))
        if set(support) & {r['index'] for r in cases}:
            raise ValueError('A past request overlaps the evaluation sample')
        specs[name] = dict(support=support, cases=sorted(cases, key=lambda x: x['index']),
                           source_protocol_sha256=digest(early_file))
    protocol = dict(code_sha256=digest(Path(__file__)), source_sha256=digest(SOURCE), seed=SEED, dialogues=specs,
                    arms=list(ARMS), thresholds=list(THRESHOLDS), matches=3, additions=1,
                    reader_model_revision=MODEL_REVISION, reader_weights=list(SHARD_HASHES),
                    embed_weights=EMBED_SHA, reader_prompt=PROMPT, temperature=0, evidence_tokens=2000,
                    scope='Simulated confirmed evidence from earlier, distinct LoCoMo questions. '
                    'Held-out evidence is used for stratification and scoring. Each feedback or matched '
                    'control can reserve one source; all arms use identical evidence caps.')
    out.mkdir(parents=True, exist_ok=True)
    destination = out / 'protocol.json'
    if destination.exists() and read_json(destination) != protocol:
        raise ValueError('Registered history experiment changed')
    if not destination.exists():
        write_json(destination, protocol)
    print({name: len(spec['cases']) for name, spec in specs.items()}, flush=True)
    return protocol, corpus


def calibrate(ids, vectors, labels):
    scores, overlaps = [], []
    for j, first in enumerate(ids):
        for second in ids[j+1:]:
            scores.append(float(vectors[first] @ vectors[second]))
            overlaps.append(bool(labels[first] & labels[second]))
    positive = sum(overlaps)
    negative = len(overlaps) - positive
    if min(positive, negative) == 0:
        raise ValueError('Calibration needs both related and unrelated support pairs')
    quality = {t: sum(s >= t and yes for s, yes in zip(scores, overlaps)) / positive
               - sum(s >= t and not yes for s, yes in zip(scores, overlaps)) / negative for t in THRESHOLDS}
    chosen = max(THRESHOLDS, key=lambda t: (quality[t], t))
    return dict(threshold=chosen, positives=positive, negatives=negative, tradeoff=quality[chosen])


def get_encoder(source):
    module = spec_from_file_location('remote_encoder', source)
    loaded = module_from_spec(module)
    module.loader.exec_module(loaded)
    return loaded.DcuEncoder()


def reserve(source, base_order, raw, config):
    selected = []
    context = ''
    for sid in [source, *base_order]:
        if sid in selected:
            continue
        text, _ = source_context([dict(source_ids=[*selected, sid])], raw)
        if len(text.encode()) <= config.budget_bytes and count_tokens(text, config.tokenizer_sha256) <= config.budget_tokens:
            selected.append(sid)
            context = text
        if len(selected) == config.max_selected_nodes:
            break
    if source not in selected:
        raise ValueError('Reserved source cannot fit in its own arm')
    copied, ids = source_context([dict(source_ids=selected)], raw)
    if copied != context:
        raise ValueError('Evidence changed during serialization')
    return ids


def retrieval(protocol, corpus, inputs, out, encoder):
    results = {}
    for name, spec in protocol['dialogues'].items():
        if name == 'conv-50':
            snapshot = Path('runs/scnet-feedback-ablation/input/full.sqlite')
            original_id = 'conv-50__cold_pair'
            if digest(snapshot) != read_json(inputs/'cold_feedback.json')['snapshot_sha256']:
                raise ValueError('Original conv-50 graph changed')
        else:
            snapshot = Path(f'runs/scnet-probe/{name}/our_build.sqlite')
            original_id = name + '__compact_paired'
        qa = corpus[name]['qa']
        with Store(snapshot) as source, Store(':memory:') as store:
            source.conn.backup(store.conn)
            if name != 'conv-50':
                pinned = read_json(Path(f'benchmarks/reproduction/{name}/memory_graph.json'))['state_sha256']
                if store.state_hash(name, original_id) != pinned:
                    raise ValueError('Restored graph differs from its published state')
            config = replace(Config(**store.get_run(original_id)['config']), embedding_digest=EMBED_SHA)
            if config.budget_tokens != protocol['evidence_tokens'] or config.tokenizer_sha256 != tokenizer_fingerprint():
                raise ValueError('Evidence budget or tokenizer differs from the frozen comparison')
            run = name + '__confirmed_history'
            store.create_run(run, name, 'static', config.to_dict())
            start_hash = store.state_hash(name, run)
            engine = Retriever(store, encoder, config)
            raw = {r['interaction_id']: r for r in store.list_raw(name)}
            notes = {r['memory_id']: r for r in store.list_nodes(name)}
            encoder.encode_many([representation(n) for n in notes.values()])
            by_source = {m: n['source_ids'][0] for m, n in notes.items() if len(n['source_ids']) == 1}
            if len(by_source) != len(notes):
                raise ValueError('Expected one original source per note')
            history = {i: set(qa[i]['evidence']) for i in spec['support']}
            vectors = {i: encoder.encode(qa[i]['question']) for i in history}
            gate = calibrate(spec['support'], vectors, history)
            union = set().union(*history.values())
            rows = []
            for case in spec['cases']:
                i = case['index']
                question = qa[i]['question']
                original = engine.retrieve(run, question)
                base = original['source_ids']
                base_order = [by_source[m] for m in original['selected_ids']]
                current = encoder.encode(question)
                ranked = sorted(history, key=lambda j: (-float(vectors[j] @ current), j))
                matched = [j for j in ranked[:protocol['matches']] if float(vectors[j] @ current) >= gate['threshold']]
                ranked_others = [by_source[m['memory_id']] for m in original['ranked'] if by_source[m['memory_id']] not in base]
                farther = sorted({s for j in ranked if float(vectors[j] @ current) < gate['threshold']
                                  for s in history[j]} - set(base))
                changes = {'static': base}
                candidates = [(sid, j) for j in matched for sid in sorted(history[j]) if sid not in base]
                if candidates and ranked_others and farther:
                    texts = [raw[s]['content'] for s, _ in candidates]
                    relevance = encoder.encode_many(texts) @ current
                    best = max(range(len(candidates)), key=lambda p: (
                        0.65 * float(vectors[candidates[p][1]] @ current) + 0.35 * float(relevance[p]), -p))
                    source, _ = candidates[best]
                    competing = {'confirmed_history': source, 'next_ranked': ranked_others[0],
                                 'distant_history': Random(f'{SEED}:{name}:{i}:placebo').choice(farther)}
                    changes.update({a: reserve(s, base_order, raw, config) for a, s in competing.items()})
                else:
                    changes.update({a: base for a in ARMS[1:]})
                gold = set(qa[i]['evidence'])
                missing = gold - set(base)
                potential = {s for j in matched for s in history[j]}
                rows.append(dict(**case, arms=changes, routed=matched, gold=sorted(gold),
                                 missing=sorted(missing), covered_by_confirmations=sorted(missing & union),
                                 covered_by_route=sorted(missing & potential)))
            if start_hash != store.state_hash(name, run):
                raise ValueError('Evaluation mutated the frozen state')
        results[name] = dict(gate=gate, cases=rows, summary=summarize(rows))
        print(name, gate, results[name]['summary'], flush=True)
        write_json(out / (name + '-retrieval.json'), results[name])
    write_json(out / 'retrieval.json', dict(protocol=protocol, dialogues=results))


def summarize(rows):
    report = {}
    for label, group in [('all', rows), ('followup', [r for r in rows if r['related']]),
                         ('separate', [r for r in rows if not r['related']])]:
        report[label] = dict(n=len(group), missed=sum(len(r['missing']) for r in group),
                            in_history=sum(len(r['covered_by_confirmations']) for r in group),
                            routed=sum(len(r['covered_by_route']) for r in group), arms={})
        for arm in ARMS:
            recall = [len(set(r['arms'][arm]) & set(r['gold']))/len(r['gold']) for r in group]
            report[label]['arms'][arm] = dict(recall=100*mean(recall),
                  changed=sum(r['arms'][arm] != r['arms']['static'] for r in group))
    return report


def score_changed(protocol, corpus, out):
    restored = read_json(out/'retrieval.json')
    if restored['protocol'] != protocol:
        raise ValueError('Retrieval registration changed')
    answer_arms = ARMS[:3]
    cases = [(name, r) for name, d in restored['dialogues'].items() for r in d['cases']]
    delta = [0.0] * len(cases)
    changed = sum(len({tuple(r['arms'][a]) for a in answer_arms}) > 1 for _, r in cases)
    print(changed, 'questions with distinct evidence for answer scoring', flush=True)
    if not changed:
        write_json(out/'answers.json', dict(protocol=protocol, cases=[], identical=len(cases), delta_points=0.0))
        return
    model = DcuModel(Path('.local/scnet_models/Qwen3.5-4B'), out/'answer_receipts')
    qa_type, score = author_scorer()
    raw_by_ns = {name: {v['interaction_id']: v for v in raw_history(corpus[name])['namespaces'][0]['raw_interactions']}
                 for name in DIALOGUES}
    rows = []
    for pos, (name, r) in enumerate(cases):
        if len({tuple(r['arms'][a]) for a in answer_arms}) <= 1:
            continue
        q = corpus[name]['qa'][r['index']]
        label = qa_type(question=q['question'], answer=str(q['answer']), category=q['category'], evidence=q['evidence'])
        arms = {}
        for arm in answer_arms:
            context, ids = source_context([dict(source_ids=r['arms'][arm])], raw_by_ns[name])
            if ids != r['arms'][arm]:
                raise ValueError('Source order changed during answer replay')
            answer = model.generate(PROMPT, context+'\nQuestion: '+q['question'], 96)
            arms[arm] = dict(answer=answer, f1=score(answer, label, False)[1]['f1'])
        delta[pos] = arms['confirmed_history']['f1'] - arms['static']['f1']
        rows.append(dict(namespace=name, index=r['index'], related=r['related'], arms=arms))
        print(name, r['index'], len(rows), '/', changed, 'scored', flush=True)
    aggregate = {}
    for kind in ('all', 'followup', 'separate'):
        chosen = [i for i, (_, r) in enumerate(cases) if kind == 'all' or r['related'] == (kind == 'followup')]
        aggregate[kind] = dict(n=len(chosen), f1_delta_points=100*mean(delta[i] for i in chosen),
                               improved=sum(delta[i] > 1e-12 for i in chosen), degraded=sum(delta[i] < -1e-12 for i in chosen))
    write_json(out/'answers.json', dict(protocol=protocol, cases=rows, summary=aggregate,
                                       identical=len(cases)-len(rows), fresh_calls=model.fresh))
    print('Paired answer summary', aggregate, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('register','retrieve','answer'))
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--encoder', type=Path)
    args = p.parse_args()
    protocol, corpus = register(args.inputs, args.output)
    if args.action == 'retrieve':
        retrieval(protocol, corpus, args.inputs, args.output, get_encoder(args.encoder))
    elif args.action == 'answer':
        score_changed(protocol, corpus, args.output)
