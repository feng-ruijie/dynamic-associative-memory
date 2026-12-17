"""Test automatically linked updates on new published MemConflict conversations."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from associative_memory.budget import count_tokens, tokenizer_fingerprint
from associative_memory.cli import read_json, write_json
from associative_memory.evidence import _bm25
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.natural_update_trial import VERIFY_PROMPT, checked_revision, word_metrics


DATASET = 'https://github.com/TaoZhen1110/MemConflict'
REVISION = 'ec51d5d36e87f7665d1337f3a88cbde95fc2a964'
DATA_SHA = '8ef9ec8589eccb86f63ab3a819a9180217405351a8d5846866721ea74babe092'
SEED = 20261208347
ARMS = ('dated', 'rank_pair', 'linked_update')
COUNTS = dict(dynamic_conflict=5, static_conflict=3, conditional_conflict=2)
OLD_POOL = 48
NEW_POOL = 16
EVIDENCE_TOKENS = 1400
MAX_NOTES = 10
BATCH = 8
READER = (
    'Answer the question using the dated user statements. If asked how a fact changed, give the previous '
    'and new values when both are supported. Distinguish different events, people and contexts. Preserve '
    'a supported earlier fact when a later remark is speculation or reports another source. A possible '
    'revision label is a pointer to check against the quoted statements. If there is insufficient evidence, '
    'reply Unknown. Give only the shortest sufficient answer.'
)
VERIFIER = VERIFY_PROMPT + (
    ' A reported contradiction from another source is insufficient. A reaffirmation, new context, or '
    'temporary exception does not replace the standing value. Verify the change using the quoted wording.'
)


def build_cases(data, out, *, seed=SEED, exclude_profiles=(), profile_count=3):
    if file_hash(data) != DATA_SHA:
        raise ValueError('MemConflict release differs from the fixed input')
    with data.open(encoding='utf-8') as source:
        personas = [json.loads(line) for line in source if line.strip()]
    rng = Random(seed)
    indices = sorted(rng.sample([i for i in range(1, len(personas)) if i not in exclude_profiles], profile_count))
    cases, histories = [], {}
    for pid in indices:
        persona = personas[pid]
        pools = defaultdict(list)
        turns = []
        seen = set()
        for session in sorted(persona['Full_Session_Chain'], key=lambda s: s['Session_ID']):
            sid, date = session['Session_ID'], session['Date']
            dialogue = session.get('Session_Dialogue') or {}
            for key in sorted(dialogue, key=lambda name: int(name.rsplit('_', 1)[1])):
                for i, message in enumerate(dialogue[key]):
                    text = message.get('content')
                    if message.get('role') == 'user' and isinstance(text, str) and text.strip():
                        turns.append(dict(id=f'{sid}/{key}/{i}', session=sid, date=date, text=text))
            for q in session.get('Session_Questions', []):
                kind = q['conflict_type']
                question, gold = q['question'], str(q['answer'])
                if kind not in COUNTS or question.casefold() in seen or len(gold.split()) < 3:
                    continue
                if kind == 'dynamic_conflict' and gold.casefold().startswith(('yes.', 'no.', 'yes,', 'no,')):
                    continue
                seen.add(question.casefold())
                pools[kind].append(dict(persona=pid, session=sid, date=date, cutoff=len(turns),
                                        qid=q['question_id'], kind=kind, question=question, reference=gold))
        for kind, size in COUNTS.items():
            cases.extend(rng.sample(pools[kind], size))
        histories[pid] = turns
    protocol = dict(dataset=DATASET, dataset_revision=REVISION, source_sha256=DATA_SHA,
                    code_sha256=file_hash(Path(__file__)), seed=seed, profiles=indices, arm_names=list(ARMS),
                    model_revision=MODEL_REVISION, weight_shas=list(SHARD_HASHES), embed_sha256=EMBED_SHA,
                    precision='BF16', tokenizer_sha256=tokenizer_fingerprint(), evidence_tokens=EVIDENCE_TOKENS,
                    max_notes=MAX_NOTES, old_pool=OLD_POOL, latest_pool=NEW_POOL, batch_size=BATCH,
                    reader=READER, verifier=VERIFIER,
                    scope='Frozen randomly selected public personas and questions, excluding the first persona used '
                          'to inspect the data layout. No generated persona profile, conflict metadata, or answer is '
                          'visible to retrieval or revision verification. Only dated user utterances at or before the '
                          'question session are searched. The same two source slots are reserved in both pair arms '
                          'when an evidence-bearing update is detected. Scores are normalized token overlap and '
                          'exact match, separate from the paper’s model-judge scores.', cases=cases)
    out.mkdir(parents=True, exist_ok=True)
    pin = out/'protocol.json'
    if pin.is_file() and read_json(pin) != protocol:
        raise ValueError('The frozen evaluation protocol differs')
    write_json(pin, protocol)
    print('MemConflict profiles', indices, 'frozen questions', dict(Counter(r['kind'] for r in cases)), flush=True)
    return protocol, histories


def choose_pool(notes, q, session):
    terms = _bm25(q, {n['id']: n['text'] for n in notes})
    ranked = sorted(range(len(notes)), key=lambda i: (-terms[notes[i]['id']], -i))
    earlier = [i for i in ranked if notes[i]['session'] < session][:OLD_POOL]
    latest = [i for i in ranked if notes[i]['session'] == session][:NEW_POOL]
    return sorted([*earlier, *latest]), terms


def rankings(encoder, q, notes, pool, lex, session):
    if not pool:
        return [], []
    vectors = encoder.encode_many([notes[i]['text'] for i in pool])
    scores = vectors @ encoder.encode(q)
    combined = dict.fromkeys(pool, 0.0)
    for weight, values in ((.75, dict(zip(pool, scores))), (.25, {i: lex[notes[i]['id']] for i in pool})):
        for rank, key in enumerate(sorted(pool, key=lambda i: (-values[i], -i)), 1):
            if values[key] > 0:
                combined[key] += weight*15/(14+rank)
    ordered = sorted(pool, key=lambda i: (-combined[i], -i))
    pairs = []
    for new in [i for i in ordered if notes[i]['session'] == session][:3]:
        similarity = dict(zip(pool, vectors @ vectors[pool.index(new)]))
        old = sorted((i for i in ordered if notes[i]['session'] < notes[new]['session']
                      and notes[i]['text'] != notes[new]['text']),
                     key=lambda i: (-(.65*similarity[i]+.35*combined[i]), -i))[:2]
        for before in old:
            pairs.append((before, new, float(.5*(combined[before]+combined[new])+.5*similarity[before])))
    return ordered, sorted(pairs, key=lambda p: (-p[2], -p[1], -p[0]))


def context(notes, order, fingerprint, *, revision=None):
    selected, text = [], ''
    for i in dict.fromkeys(order):
        proposed = sorted([*selected, i])
        block = '\n'.join(f"[{notes[k]['id']}] {notes[k]['date']} | {notes[k]['text']}" for k in proposed)
        if revision and all(k in proposed for k in revision['pair']):
            old, new = (notes[k]['id'] for k in revision['pair'])
            block += f"\nPossible revision from [{old}] {revision['old']!r} to [{new}] {revision['new']!r}."
        if count_tokens(block, fingerprint) <= EVIDENCE_TOKENS:
            text, selected = block, proposed
        if len(selected) >= MAX_NOTES:
            break
    return dict(text=text, sources=[notes[k]['id'] for k in selected])


def retrieve(protocol, histories, out, encoder):
    rows = []
    for case in protocol['cases']:
        notes = histories[case['persona']][:case['cutoff']]
        pool, lex = choose_pool(notes, case['question'], case['session'])
        ordered, pairs = rankings(encoder, case['question'], notes, pool, lex, case['session'])
        rows.append(dict(case=case, order=ordered, pairs=pairs))
        print('Retrieved', case['persona'], case['session'], case['qid'], len(pairs), 'candidate pairs', flush=True)
    write_json(out/'retrieval.json', dict(protocol=protocol, cases=rows))


def score(protocol, histories, out, model_dir):
    frozen = read_json(out/'retrieval.json')
    if frozen['protocol'] != protocol:
        raise ValueError('Retrieval differs from the registered input')
    model = DcuModel(model_dir, out/'receipts')
    queue = [(r, pair) for r in frozen['cases'] for pair in r['pairs']]
    prompts = []
    for r, (old, new, _) in queue:
        notes = histories[r['case']['persona']]
        prompts.append(f"Earlier ({notes[old]['date']}): {notes[old]['text']}\n"
                       f"Later ({notes[new]['date']}): {notes[new]['text']}")
    judgments = iter(model.generate_many(VERIFIER, prompts, 112, BATCH))
    rows = []
    for row in frozen['cases']:
        case, order = row['case'], row['order']
        notes = histories[case['persona']]
        decisions, accepted = [], None
        for old, new, quality in row['pairs']:
            raw = next(judgments)
            validated = checked_revision(raw, notes[old], notes[new], allow_single_digit=True)
            if validated and accepted is None:
                accepted = dict(pair=[old,new], **validated)
            decisions.append(dict(older_id=notes[old]['id'], later_id=notes[new]['id'], similarity=quality,
                                  decision=validated, response=raw))
        fingerprint = protocol['tokenizer_sha256']
        base = context(notes, order, fingerprint)
        arms = {a: base for a in ARMS}
        if accepted is not None:
            best = row['pairs'][0][:2]
            arms['rank_pair'] = context(notes, [*best, *order], fingerprint)
            arms['linked_update'] = context(notes, [*accepted['pair'], *order], fingerprint, revision=accepted)
        rows.append(dict(**case, arms=arms, decisions=decisions, accepted=accepted))
    write_json(out/'contexts.json', dict(protocol=protocol, cases=rows))
    prompts = [r['arms'][arm]['text']+f"\nQuestion as of {r['date']}: {r['question']}" for r in rows for arm in ARMS]
    answers = iter(model.generate_many(READER, prompts, 86, BATCH))
    for row in rows:
        for arm in ARMS:
            value = next(answers)
            f1, exact = word_metrics(value, row['reference'])
            row['arms'][arm].update(answer=value, f1=f1, exact=exact)
    subgroups = dict(all=rows, linked=[r for r in rows if r['accepted'] is not None])
    subgroups.update({kind: [r for r in rows if r['kind'] == kind] for kind in COUNTS})
    summary = {kind: dict(n=len(items), arms={arm: dict(f1=100*mean(r['arms'][arm]['f1'] for r in items),
                   exact=sum(r['arms'][arm]['exact'] for r in items),
                   changed=sum(r['arms'][arm]['text']!=r['arms']['dated']['text'] for r in items)) for arm in ARMS})
               for kind, items in subgroups.items() if items}
    write_json(out/'results.json', dict(protocol=protocol, summary=summary, cases=rows,
                                       generated=model.fresh, batches=model.fresh_batches))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('register','retrieve','answer'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--encoder', type=Path)
    parser.add_argument('--model-dir', type=Path)
    args = parser.parse_args()
    protocol, histories = build_cases(args.data, args.output)
    if args.phase == 'retrieve':
        retrieve(protocol, histories, args.output, get_encoder(args.encoder))
    if args.phase == 'answer':
        score(protocol, histories, args.output, args.model_dir)
