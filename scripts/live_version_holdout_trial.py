"""Compare chronological linked retrieval and plain retrieval under exact input caps."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from random import Random
from statistics import mean, median
from time import perf_counter

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_budget_sweep_audit import answer_flags, answer_mentions
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_version_priority_trial import PROMPT, episodes, questions
from scripts.memconflict_pool_audit import tokens, user_notes
from scripts.memconflict_revision_trial import DATA_SHA


CAPS = (600, 1400)
VIEWS = ('history', 'linked_history')
SEED = 20261210211
CANDIDATES = 128
ANSWER_TOKENS = 64
BATCH = 4
TOKENIZER_SHA = '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'
TEMPLATE_SHA = 'a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715'


def register(data, earlier, out):
    if file_hash(data) != DATA_SHA:
        raise ValueError('MemConflict source differs from the registered data')
    excluded = set()
    for file in earlier:
        record = read_json(file)
        cohort = record.get('base', record.get('sample', record))
        excluded.update(case['persona'] for case in cohort['cases'])
    if not excluded:
        raise ValueError('The holdout needs previously used personas to exclude')

    selected, histories = [], {}
    with data.open(encoding='utf-8') as source:
        for persona, line in enumerate(source):
            if persona in excluded or not line.strip():
                continue
            profile = json.loads(line)
            notes = list(user_notes(profile))
            order = {row['id']: turn for turn, row in enumerate(notes, 1)}
            eligible = [entry for entry in episodes(profile, notes) if order[entry['witnesses'][-1]] >= 250]
            Random(f'{SEED}:{persona}').shuffle(eligible)
            distinct = {}
            for entry in eligible:
                distinct.setdefault(entry['field'], entry)
            for entry in list(distinct.values())[:3]:
                old, middle, latest = entry['witnesses']
                selected.append(dict(persona=persona, **entry, boundary=order[latest],
                                     questions=questions(entry, order[old], order[middle])[:2]))
                histories[persona] = notes
    if len(histories) < 3:
        raise ValueError('Too few unused personas for a holdout')

    plan = dict(data_sha256=DATA_SHA, code_sha256=file_hash(Path(__file__)),
                memory_sha256=file_hash(Path('associative_memory/live_memory.py')),
                prior_protocols={str(path): file_hash(path) for path in earlier},
                excluded_personas=sorted(excluded), personas=sorted(histories), seed=SEED,
                episodes=selected, caps=list(CAPS), views=list(VIEWS), candidates=CANDIDATES,
                model_revision=MODEL_REVISION, model_weights=list(SHARD_HASHES), encoder_sha256=EMBED_SHA,
                tokenizer_sha256=TOKENIZER_SHA, chat_template_sha256=TEMPLATE_SHA, precision='BF16',
                answer_tokens=ANSWER_TOKENS, batch_size=BATCH, attention='eager', prompt=PROMPT,
                scope='Unused personas from five prior protocols. Up to three distinct attributes per persona '
                      'from a seeded ordering of annotated two-change episodes with at least 250 visible turns. '
                      'Both methods pack the same ranked seed depth under identical full-chat token caps '
                      'and show original messages chronologically. Linked retrieval expands known version links.')
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out/'protocol.json'
    if protocol_path.is_file() and read_json(protocol_path) != plan:
        raise ValueError('Holdout registration changed')
    write_json(protocol_path, plan)
    print('REGISTERED', len(selected), 'episodes', 2 * len(selected), 'questions', sorted(histories), flush=True)
    return plan, histories


def reader_message(context, boundary, question):
    return context + f'\nTurn boundary: {boundary}.\nQuestion: {question}'


def count_input(tokenizer, message):
    messages = [dict(role='system', content=PROMPT), dict(role='user', content=message)]
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            enable_thinking=False, return_dict=True)
    return len(encoded['input_ids'])


def retrieve(plan, histories, args):
    from transformers import AutoTokenizer

    for name, expected in [('tokenizer.json', TOKENIZER_SHA), ('chat_template.jinja', TEMPLATE_SHA)]:
        if file_hash(args.model_dir/name) != expected:
            raise ValueError(f'Scoring tokenizer differs: {name}')
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    encoder = get_encoder(args.encoder)
    prepared = []
    for index, entry in enumerate(plan['episodes']):
        old, middle, latest = entry['witnesses']
        updates = {middle: old, latest: middle}
        with LiveMemory(':memory:') as memory:
            for note in histories[entry['persona']][:entry['boundary']]:
                memory.append('holdout', note['id'], note['text'], replaces=updates.get(note['id']))
            for question in entry['questions']:
                wanted = latest if question['kind'] == 'current' else middle

                @lru_cache(maxsize=2048)
                def input_for(context):
                    return count_input(tokenizer, reader_message(context, entry['boundary'], question['text']))

                for cap in CAPS:
                    for view in VIEWS:
                        found = memory.recall('holdout', question['text'], view=view, encoder=encoder,
                                              limit=CANDIDATES+2, candidate_limit=CANDIDATES,
                                              budget_bytes=50_000_000, follow_possible=False,
                                              context_fits=lambda context: input_for(context) <= cap)
                        context = found['context']
                        token_count = input_for(context)
                        sequences = [row['seq'] for row in found['records']]
                        if token_count > cap or sequences != sorted(sequences) or found['as_of'] != entry['boundary']:
                            raise ValueError('Packed input violated the frozen protocol')
                        sources = found['source_ids']
                        prepared.append(dict(episode=index, persona=entry['persona'], kind=question['kind'],
                                             cap=cap, view=view, sources=sources, input_tokens=token_count,
                                             witness=wanted in sources, both_versions=middle in sources and latest in sources,
                                             value_visible=answer_mentions(tokens(context), question['expected']),
                                             message=reader_message(context, entry['boundary'], question['text']),
                                             expected=question['expected'], alternatives=question['alternatives']))
                input_for.cache_clear()
        print('RETRIEVED', index+1, entry['persona'], entry['field'], len(prepared), flush=True)
    write_json(args.output/'retrieval.json', dict(protocol=plan, rows=prepared))


def summarize(rows):
    groups = []
    for kind in ('all', 'current', 'previous'):
        for cap in CAPS:
            for view in VIEWS:
                group = [row for row in rows if row['cap'] == cap and row['view'] == view
                         and (kind == 'all' or row['kind'] == kind)]
                groups.append(dict(kind=kind, cap=cap, view=view, n=len(group),
                                   correct=sum(r['correct'] for r in group),
                                   witness=sum(r['witness'] for r in group),
                                   both_versions=sum(r['both_versions'] for r in group),
                                   unknown=sum(r['unknown'] for r in group),
                                   wrong_version=sum(r['wrong_version'] for r in group),
                                   mean_input=mean(r['input_tokens'] for r in group),
                                   median_unused=median(cap - r['input_tokens'] for r in group)))
    pairs = []
    by_key = {(r['episode'], r['kind'], r['cap'], r['view']): r for r in rows}
    for baseline, linked in [(cap, cap) for cap in CAPS] + [(CAPS[-1], CAPS[0])]:
        plain = [row for row in rows if (row['cap'], row['view']) == (baseline, 'history')]
        matches = [(row, by_key[row['episode'], row['kind'], linked, 'linked_history']) for row in plain]
        pairs.append(dict(history_cap=baseline, linked_cap=linked,
                          linked_wins=sum(b['correct'] and not a['correct'] for a, b in matches),
                          linked_losses=sum(a['correct'] and not b['correct'] for a, b in matches),
                          mean_input_delta=mean(b['input_tokens'] - a['input_tokens'] for a, b in matches)))
    return dict(groups=groups, pairs=pairs)


def score(plan, args):
    retrieval = read_json(args.output/'retrieval.json')
    if retrieval['protocol'] != plan or len(retrieval['rows']) != 8 * len(plan['episodes']):
        raise ValueError('Incomplete or unregistered retrieval')
    rows = retrieval['rows']
    start = perf_counter()
    reader = DcuModel(args.model_dir, args.output/'receipts')
    if any(count_input(reader.tokenizer, r['message']) != r['input_tokens'] for r in rows):
        raise ValueError('Inference tokenizer differs from the budget checks')
    answers = reader.generate_many(PROMPT, [r['message'] for r in rows], ANSWER_TOKENS, BATCH)
    for row, reply in zip(rows, answers, strict=True):
        row.update(answer=reply, visible_answer_tokens=len(reader.tokenizer(reply, add_special_tokens=False).input_ids),
                   **answer_flags(reply, row['expected'], row['alternatives']))
    summary = summarize(rows)
    write_json(args.output/'results.json', dict(protocol=plan, rows=rows, summary=summary,
                                               generated=reader.fresh, batches=reader.fresh_batches,
                                               scoring_seconds=perf_counter()-start))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('register', 'retrieve', 'score'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--prior-cohort', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--encoder', type=Path)
    parser.add_argument('--model-dir', type=Path)
    args = parser.parse_args()
    protocol, histories = register(args.data, args.prior_cohort, args.output)
    if args.phase == 'retrieve':
        if args.encoder is None or args.model_dir is None:
            parser.error('retrieve needs --encoder and --model-dir')
        retrieve(protocol, histories, args)
    elif args.phase == 'score':
        if args.model_dir is None:
            parser.error('score needs --model-dir')
        score(protocol, args)
