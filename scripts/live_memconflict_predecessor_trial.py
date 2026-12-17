"""Compare an earlier related memory and timeline-aware reading on unused native questions."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from statistics import mean

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import render_turn
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_automatic_links_trial import get_reader, writer_input_size
from scripts.live_memconflict_native_trial import COUNTS, PROMPT as STANDARD
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_previous_direct_transfer import native_instruction
from scripts.live_version_holdout_trial import (
    ANSWER_TOKENS, BATCH, CANDIDATES, CAPS, TEMPLATE_SHA, TOKENIZER_SHA, reader_message,
)
from scripts.memconflict_pool_audit import annotated_pairs, contains, tokens, user_notes
from scripts.memconflict_revision_trial import DATA_SHA
from scripts.natural_update_trial import word_metrics


SEED = 2026121114
PERSONAS = 8
PROMPTS = {'standard': STANDARD, 'backward': native_instruction(STANDARD)}
POLICIES = ('history', 'predecessor')
PRIOR_FILENAMES = {'protocol.json', 'results.json', 'read_results.json', 'audited.json', 'scores.json'}


def question_records(data):
    if isinstance(data, dict):
        if type(data.get('persona')) is int and isinstance(data.get('question'), str):
            yield data
        for value in data.values():
            yield from question_records(value)
    elif isinstance(data, list):
        for value in data:
            yield from question_records(value)


def exclusion_index(root, output):
    known_ids, known_text, hashes = set(), set(), {}
    for directory, dirs, files in os.walk(root):
        here = Path(directory)
        dirs[:] = sorted(name for name in dirs if name not in ('receipts', 'sources')
                         and (here / name).resolve() != output.resolve())
        for name in sorted(PRIOR_FILENAMES.intersection(files)):
            path = here / name
            data = read_json(path)
            records = list(question_records(data))
            if not records:
                continue
            hashes[path.relative_to(root).as_posix()] = file_hash(path)
            for row in records:
                known_text.add(tokens(row['question']))
                for field in ('id', 'question_id', 'qid'):
                    if field in row:
                        known_ids.add((row['persona'], str(row[field])))
    return known_ids, known_text, hashes


def eligible_questions(profile, persona, notes, used_ids, used_text):
    counts = Counter(row['session'] for row in notes)
    pools = defaultdict(list)
    boundary, seen = 0, set(used_text)
    for session in sorted(profile['Full_Session_Chain'], key=lambda row: row['Session_ID']):
        sid = session['Session_ID']
        boundary += counts[sid]
        if not boundary:
            continue
        for item in session.get('Session_Questions', []):
            kind, question, answer = item.get('conflict_type'), item.get('question'), item.get('answer')
            if kind not in COUNTS or not isinstance(question, str) or not question.strip() or answer is None:
                continue
            key, qid = tokens(question), str(item['question_id'])
            if key in seen or (persona, qid) in used_ids:
                continue
            seen.add(key)
            pools[kind].append(dict(persona=persona, session=sid, boundary=boundary, kind=kind, id=qid,
                                    question=question, reference=str(answer)))
    return pools


def register(args):
    if file_hash(args.data) != DATA_SHA:
        raise ValueError('Expected the pinned MemConflict source')
    previous = read_json(args.previous)
    if previous['protocol']['source_pins']['data_sha256'] != DATA_SHA:
        raise ValueError('The previous reader comparison used a different corpus')
    excluded_personas = {row['persona'] for row in previous['rows']}
    used_ids, used_text, hashes = exclusion_index(args.prior_runs, args.output)
    profiles = {}
    with args.data.open(encoding='utf-8') as source:
        for persona, line in enumerate(source):
            if persona not in excluded_personas:
                profiles[persona] = json.loads(line)
    order = sorted(profiles)
    Random(SEED).shuffle(order)
    cases, streams = [], {}
    for persona in order:
        profile = profiles[persona]
        notes = list(user_notes(profile))
        pools = eligible_questions(profile, persona, notes, used_ids, used_text)
        if any(len(pools[kind]) < count for kind, count in COUNTS.items()):
            continue
        chosen = [case for kind, count in COUNTS.items()
                  for case in Random(f'{SEED}:{persona}:{kind}').sample(pools[kind], count)]
        used_text.update(tokens(case['question']) for case in chosen)
        cases.extend(chosen)
        streams[persona] = notes[:max(case['boundary'] for case in chosen)]
        if len(streams) == PERSONAS:
            break
    if len(streams) != PERSONAS:
        raise ValueError(f'Found only {len(streams)} independent question sets in registered personas')
    plan = dict(code_sha256=file_hash(Path(__file__)), data_sha256=DATA_SHA, seed=SEED,
                prior_comparison_sha256=file_hash(args.previous), excluded_personas=sorted(excluded_personas),
                question_exclusion_files=hashes, personas=sorted(streams), cases=cases,
                profile_counts=COUNTS, caps=list(CAPS), candidates=CANDIDATES, policies=list(POLICIES), prompts=PROMPTS,
                encoder_sha256=EMBED_SHA, encoder_code_sha256=file_hash(args.encoder),
                model_revision=MODEL_REVISION, model_weights=list(SHARD_HASHES), tokenizer_sha256=TOKENIZER_SHA,
                template_sha256=TEMPLATE_SHA, answer_tokens=ANSWER_TOKENS, batch_size=BATCH,
                scope='Previously unscored questions in personas excluded from the prior prompt comparison; '
                      'other methods have used these personas. Each reader sees the same evidence for its retrieval '
                      'policy. A predecessor comes from an earlier session and maximizes positive question similarity '
                      'times similarity to the top hit. No reference answers or change annotations rank evidence.')
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'protocol.json'
    if path.is_file() and read_json(path) != plan:
        raise ValueError('The question cohort or experiment settings changed')
    write_json(path, plan)
    print('HELD_OUT_NATIVE', len(cases), 'questions across', sorted(streams), 'prior protocols', len(hashes), flush=True)
    return plan, streams, profiles


def previous_hit(anchor, notes, scores, similarities):
    candidates = (i for i in range(anchor) if notes[i]['session'] != notes[anchor]['session']
                  and scores[i] > 0 and similarities[i] > 0)
    return max(candidates, key=lambda i: (float(scores[i] * similarities[i]), i), default=None)


def fill(ranked, cap, size, predecessor=None):
    selected = []
    if ranked and predecessor is not None and size(tuple(sorted((ranked[0], predecessor)))) <= cap:
        selected.extend((ranked[0], predecessor))
    for index in ranked[:CANDIDATES]:
        if index not in selected and size(tuple(sorted((*selected, index)))) <= cap:
            selected.append(index)
    return tuple(sorted(selected))


def pack(case, notes, records, vectors, encoder, tokenizer):
    boundary = case['boundary']
    scores = vectors[:boundary] @ encoder.encode(case['question'])
    ranked = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (float(scores[i]), i), reverse=True)
    anchor = ranked[0] if ranked else None
    predecessor = None if anchor is None else previous_hit(anchor, notes, scores, vectors[:anchor] @ vectors[anchor])

    @lru_cache(maxsize=1024)
    def message(indices):
        return reader_message('\n'.join(records[i] for i in indices), boundary, case['question'])

    @lru_cache(maxsize=1024)
    def sizes(indices):
        prompt = message(indices)
        return {key: writer_input_size(tokenizer, instruction, prompt) for key, instruction in PROMPTS.items()}

    rows = []
    for cap in CAPS:
        for retrieval in POLICIES:
            companion = predecessor if retrieval == 'predecessor' else None
            indices = fill(ranked, cap, lambda ids: max(sizes(ids).values()), companion)
            counts = sizes(indices)
            if max(counts.values()) > cap or any(i >= boundary for i in indices):
                raise ValueError('Evidence exceeds its registered budget or turn boundary')
            text = message(indices)
            for reader in PROMPTS:
                rows.append(dict(case, cap=cap, retrieval=retrieval, reader=reader, message=text,
                                 sources=[notes[i]['id'] for i in indices], input_tokens=counts[reader],
                                 anchor=None if anchor is None else notes[anchor]['id'],
                                 earlier=None if predecessor is None else notes[predecessor]['id'],
                                 earlier_in_context=predecessor is not None and predecessor in indices))
    return rows


def annotate(case_rows, profile):
    sessions = {s['Session_ID']: s for s in profile['Full_Session_Chain']}
    for row in case_rows:
        updates = sessions[row['session']].get('Updated_Attributes') or []
        pairs = annotated_pairs(updates, row['reference']) if row['kind'] == 'dynamic_conflict' else []
        evidence = tokens(row['message'].rsplit('\nTurn boundary:', 1)[0])
        row['label_pairs'] = [dict(p, old_visible=contains(evidence, p['prior']), new_visible=contains(evidence, p['latest']))
                              for p in pairs]


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row['retrieval'], row['reader'], row['cap'])
        groups[(*key, 'all')].append(row)
        groups[(*key, row['kind'])].append(row)
    return [dict(retrieval=retrieval, reader=reader, cap=cap, kind=kind, n=len(group),
                 f1=100 * mean(r['f1'] for r in group), exact=sum(r['exact'] for r in group),
                 unknown=sum(r['answer'].strip().strip('.').casefold() == 'unknown' for r in group),
                 mean_input=mean(r['input_tokens'] for r in group), mean_output=mean(r['output_tokens'] for r in group),
                 companions=sum(r['earlier_in_context'] for r in group),
                 audited_pairs=sum(len(r['label_pairs']) for r in group),
                 old_value_mentions=sum(p['old_visible'] for r in group for p in r['label_pairs']),
                 both_value_mentions=sum(p['old_visible'] and p['new_visible'] for r in group for p in r['label_pairs']))
            for (retrieval, reader, cap, kind), group in sorted(groups.items())]


def run(args, plan, streams, profiles):
    for name, expected in [('tokenizer.json', TOKENIZER_SHA), ('chat_template.jinja', TEMPLATE_SHA)]:
        if file_hash(args.model_dir / name) != expected:
            raise ValueError(f'The reader {name} changed')
    encoder, reader = get_encoder(args.encoder), get_reader(args)
    rows = []
    for persona, notes in streams.items():
        records = [render_turn(dict(turn_id=n['id'], seq=i, topic='', content=n['text'])) for i, n in enumerate(notes, 1)]
        vectors = encoder.encode_many(['\n' + n['text'] for n in notes])
        group = [row for case in plan['cases'] if case['persona'] == persona
                 for row in pack(case, notes, records, vectors, encoder, reader.tokenizer)]
        annotate(group, profiles[persona])
        rows.extend(group)
        print('HELD_OUT_RETRIEVED', persona, len(rows), flush=True)
    expected = len(plan['cases']) * len(CAPS) * len(POLICIES) * len(PROMPTS)
    if len(rows) != expected:
        raise ValueError('The result does not cover every registered comparison')
    for key, prompt in PROMPTS.items():
        group = [row for row in rows if row['reader'] == key]
        answers = reader.generate_many(prompt, [r['message'] for r in group], ANSWER_TOKENS, BATCH)
        for row, answer in zip(group, answers, strict=True):
            f1, exact = word_metrics(answer, row['reference'])
            row.update(answer=answer, f1=f1, exact=exact,
                       request_sha256=sha256(row.pop('message').encode()).hexdigest(),
                       output_tokens=len(reader.tokenizer(answer, add_special_tokens=False).input_ids))
    summary = summarize(rows)
    write_json(args.output / 'results.json', dict(protocol=plan, rows=rows, summary=summary, generated=reader.fresh))
    print('HELD_OUT_COMPLETE', len(rows), 'comparisons', reader.fresh, 'new generations', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('register', 'run'), required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--prior-runs', type=Path, required=True)
    parser.add_argument('--encoder', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    fixed, streams, profiles = register(args)
    if args.phase == 'run':
        run(args, fixed, streams, profiles)
