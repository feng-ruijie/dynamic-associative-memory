"""Shared MemConflict cohort, causal prefixes, and exact answer budgets."""
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json
from scripts.live_automatic_links_trial import writer_input_size
from scripts.live_memconflict_native_trial import PROMPT
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_version_holdout_trial import ANSWER_TOKENS, BATCH, CAPS, TEMPLATE_SHA, TOKENIZER_SHA, reader_message
from scripts.memconflict_pool_audit import user_notes
from scripts.memconflict_revision_trial import DATA_SHA
from scripts.natural_update_trial import word_metrics


COHORT_SHA = 'dfa8e786a266043b8ed32421172c30c566ce0ee1dc72640d97846814eac05db7'


def load_sample(protocol, data):
    if file_hash(protocol) != COHORT_SHA or file_hash(data) != DATA_SHA:
        raise ValueError('The registered test cohort or dataset changed')
    base = read_json(protocol)
    if (base['model_revision'] != MODEL_REVISION or base['model_weights'] != list(SHARD_HASHES)
            or base['prompts']['standard'] != PROMPT or base['caps'] != list(CAPS)):
        raise ValueError('The registered test reader changed')
    cases = [row for row in base['cases'] if row['kind'] != 'dynamic_conflict']
    if Counter(row['kind'] for row in cases) != {'static_conflict': 16, 'conditional_conflict': 16}:
        raise ValueError('Expected the original 32 non-update questions')
    people = set(row['persona'] for row in cases)
    horizons = {i: max(c['boundary'] for c in cases if c['persona'] == i) for i in people}
    histories = {}
    with data.open(encoding='utf-8') as file:
        for i, line in enumerate(file):
            if i in people:
                stream = list(user_notes(json.loads(line)))[:horizons[i]]
                if len(stream) != horizons[i]:
                    raise ValueError('A history is shorter than its registered boundary')
                histories[i] = stream
    for case in cases:
        notes = histories[case['persona']]
        if sum(note['session'] <= case['session'] for note in notes) != case['boundary']:
            raise ValueError('A question boundary splits its session')
    return cases, histories


def reader_pins(model_dir):
    for name, expected in [('tokenizer.json', TOKENIZER_SHA), ('chat_template.jinja', TEMPLATE_SHA)]:
        if file_hash(model_dir / name) != expected:
            raise ValueError(f'Unexpected reader {name}')
    return dict(model_revision=MODEL_REVISION, weights=list(SHARD_HASHES), tokenizer_sha256=TOKENIZER_SHA,
                template_sha256=TEMPLATE_SHA, prompt=PROMPT, caps=list(CAPS),
                answer_tokens=ANSWER_TOKENS, batch_size=BATCH)


def pack(case, evidence, tokenizer, name, *, rewrite_input=0):
    """Pack relevance-ordered entries and show their content in chronological order."""
    rows = []
    for cap in CAPS:
        chosen = []
        message = reader_message('', case['boundary'], case['question'])
        for entry in evidence:
            trial = sorted([*chosen, entry], key=lambda e: e['seq'])
            text = '\n'.join(e['text'] for e in trial)
            request = reader_message(text, case['boundary'], case['question'])
            if writer_input_size(tokenizer, PROMPT, request) <= cap:
                chosen, message = trial, request
        cost = writer_input_size(tokenizer, PROMPT, message)
        if cost > cap or any(entry['seq'] > case['boundary'] for entry in chosen):
            raise ValueError('Baseline exceeds its input or time boundary')
        rows.append(dict(case, cap=cap, retrieval=name, reader='standard', input_tokens=cost,
                         rewrite_input=rewrite_input, total_query_input=cost + rewrite_input,
                         sources=[s for entry in chosen for s in entry['sources']],
                         evidence=[e['text'] for e in chosen], message=message))
    return rows


def score(rows, reader):
    if len(rows) != 64 or len({(r['persona'], r['session'], r['id'], r['cap']) for r in rows}) != 64:
        raise ValueError('Expected two budgets for each of the 32 questions')
    replies = reader.generate_many(PROMPT, [row['message'] for row in rows], ANSWER_TOKENS, BATCH)
    for row, reply in zip(rows, replies, strict=True):
        f1, exact = word_metrics(reply, row['reference'])
        row.update(answer=reply, f1=f1, exact=exact,
                   request_sha256=sha256(row.pop('message').encode()).hexdigest(),
                   output_tokens=len(reader.tokenizer(reply, add_special_tokens=False).input_ids))
    return [dict(cap=cap, n=len(group), word_f1=100 * mean(r['f1'] for r in group),
                 mean_input=mean(r['input_tokens'] for r in group),
                 mean_total_query_input=mean(r['total_query_input'] for r in group),
                 unknown=sum(r['answer'].strip().strip('.').casefold() == 'unknown' for r in group))
            for cap in CAPS for group in [[r for r in rows if r['cap'] == cap]]]
