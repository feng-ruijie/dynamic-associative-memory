"""Compare fragment edits with whole-turn corrections on paired LoCoMo questions."""
import argparse
import re
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory, render_turn
from associative_memory.official_pilot import SOURCE, digest
from associative_memory.official_pilot_report import author_scorer
from associative_memory.official_replication import raw_history
from scripts.confirmed_history_trial import get_encoder
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash


CASES = (
    ('conv-26', 92, 93, 'Norway', None, None),
    ('conv-26', 131, 130, 'Hozier', 'Ed Sheeran\'s "Perfect"', 'Hozier\'s "Cherry Wine"'),
    ('conv-41', 104, 103, '12 years', None, None),
    ('conv-41', 121, 120, 'a few homes had minor water damage', None, 'a few homes had minor water damage.'),
    ('conv-41', 145, 144, 'relaxing and memorable', None, None),
    ('conv-42', 138, 137, 'a manuscript archive', None, 'manuscript archive'),
    ('conv-42', 117, 118, 'raspberry', None, None),
    ('conv-42', 163, 164, 'Interstellar', None, '"Interstellar"'),
    ('conv-44', 70, 71, 'agility training', None, None),
    ('conv-47', 79, 78, 'Finn', None, None),
    ('conv-47', 122, 123, '$15', None, None),
    ('conv-48', 149, 150, 'Stardew Valley', None, None),
    ('conv-49', 140, 142, 'a sense of calm and curiosity', None, None),
    ('conv-50', 90, 89, 'adds a darker atmosphere', None, None),
)
ARMS = ('append_only', 'whole_turn', 'linked_pair', 'fragment_edit')
UPDATED = 'confirmed-edit'
LIMIT = 6
BUDGET = 6000
DELAY = 24
PROMPT = ('Answer using the dialogue excerpts. A later, explicit correction replaces the stated detail '
          'in the earlier reference. Keep unrelated facts from the original statement. Match the person '
          'and event in the question. Output a short answer only; say Unknown if evidence is insufficient.')


def find_quote(text, quote):
    matches = list(re.finditer(r'(?<!\w)' + re.escape(quote.strip()) + r'(?!\w)', text, flags=re.I))
    if len(matches) != 1:
        raise ValueError('The chosen fact must occur exactly once in its original turn')
    return matches[0]


def register(out, batch_size=1, reuse=None):
    corpus = {scene['sample_id']: scene for scene in read_json(SOURCE)}
    raw = {name: raw_history(scene)['namespaces'][0]['raw_interactions'] for name, scene in corpus.items()}
    cases = []
    for namespace, changed, kept, value, full_old, full_new in CASES:
        qa = corpus[namespace]['qa']
        a, b = qa[changed], qa[kept]
        if len(a['evidence']) != 1 or a['evidence'] != b['evidence']:
            raise ValueError('Both original answers must refer to the same single turn')
        source_id = a['evidence'][0]
        source = next(t['content'] for t in raw[namespace] if t['interaction_id'] == source_id)
        edit = find_quote(source, full_old or a['answer'])
        untouched = find_quote(source, b['answer'])
        if edit.start() < untouched.end() and untouched.start() < edit.end():
            raise ValueError('The two answers must be independent fragments')
        cases.append(dict(namespace=namespace, changed=changed, preserved=kept, source_id=source_id,
                          old_quote=edit.group(), replacement=full_new or value, expected=value,
                          independent_quote=untouched.group()))
    plan = dict(cases=cases, source_sha256=digest(SOURCE), code_sha256=file_hash(Path(__file__)),
                memory_sha256=file_hash(Path(__file__).parents[1]/'associative_memory/live_memory.py'),
                model_revision=MODEL_REVISION, weight_shas=list(SHARD_HASHES), arms=list(ARMS),
                limit=LIMIT, byte_budget=BUDGET, delay_turns=DELAY, batch_size=batch_size,
                scope='Original LoCoMo compound utterances and two original questions per utterance. '
                'A user-confirmed change to one exact fragment is simulated. '
                'Linked-pair baseline can show the accepted correction alongside the original when either is retrieved.')
    if reuse is not None:
        plan['reused_retrieval_sha256'] = digest(reuse)
    out.mkdir(parents=True, exist_ok=True)
    file = out/'protocol.json'
    if file.exists() and read_json(file) != plan:
        raise ValueError('The fragment trial differs from its fixed protocol')
    if not file.exists():
        write_json(file, plan)
    print(len(cases), 'compound observations from', len({r['namespace'] for r in cases}), 'dialogues', flush=True)
    return plan, corpus, raw


def overlay(base, old, correction, target):
    if target not in base['source_ids'] and UPDATED not in base['source_ids']:
        return base
    pick = []
    for row in (old, correction, *base['records']):
        if len(pick) == LIMIT or row['turn_id'] in {r['turn_id'] for r in pick}:
            continue
        proposed = sorted([*pick, row], key=lambda r: r['seq'])
        text = '\n'.join(render_turn(r) for r in proposed)
        if len(text.encode()) <= BUDGET:
            pick = proposed
    return dict(source_ids=[r['turn_id'] for r in pick], context='\n'.join(render_turn(r) for r in pick))


def retrieve(plan, corpus, raw, out, encoder):
    rows = []
    names = sorted({r['namespace'] for r in plan['cases']})
    for case in plan['cases']:
        name = case['namespace']
        topic = corpus[name]['qa']
        # The following messages introduce unrelated topics without leaking the modified reply.
        other = names[(names.index(name)+1) % len(names)]
        original = raw[name]
        delay = raw[other][8:8+DELAY]
        target = case['source_id']
        correction = f"Correction to [{target}]: replace {case['old_quote']!r} with {case['replacement']!r}."
        namespace = 'live'
        with LiveMemory(':memory:') as base, LiveMemory(':memory:') as whole, LiveMemory(':memory:') as partial:
            memories = (base, whole, partial)
            for turn in original:
                for mem in memories:
                    cutoff = mem.append(namespace, turn['interaction_id'], turn['content'])
            base.append(namespace, UPDATED, correction)
            whole.append(namespace, UPDATED, correction, replaces=target)
            partial.append(namespace, UPDATED, case['replacement'], replaces=target, old_text=case['old_quote'])
            for turn in delay:
                for mem in memories:
                    mem.append(namespace, 'later-'+turn['interaction_id'], turn['content'])
            original_row = next(r for r in base.turns(namespace, as_of=cutoff) if r['turn_id'] == target)
            new_text = next(r for r in base.turns(namespace) if r['turn_id'] == UPDATED)
            edited = next(r for r in partial.turns(namespace) if r['turn_id'] == UPDATED)
            if (case['independent_quote'] not in edited['content'] or edited['old_text'] != case['old_quote']
                    or edited['content'] != original_row['content'].replace(case['old_quote'], case['replacement'], 1)):
                raise ValueError('Unchanged source text did not survive atomically')
            groups = {}
            for task in ('changed', 'preserved'):
                question = topic[case[task]]['question']
                retrieved = [mem.recall(namespace, question, limit=LIMIT, budget_bytes=BUDGET, encoder=encoder)
                             for mem in memories]
                before = [mem.recall(namespace, question, as_of=cutoff, limit=LIMIT,
                                     budget_bytes=BUDGET, encoder=encoder) for mem in memories]
                if len({r['context_hash'] for r in before}) != 1 or any(UPDATED in r['source_ids'] for r in before):
                    raise ValueError('Branches differed before the correction')
                merged = overlay(retrieved[0], original_row, new_text, target)
                arms = dict(zip(ARMS, (retrieved[0], retrieved[1], merged, retrieved[2])))
                groups[task] = {arm: dict(context=r['context'], sources=r['source_ids'],
                     updated_visible=UPDATED in r['source_ids'], independent_visible=(target in r['source_ids']
                         or (arm == 'fragment_edit' and UPDATED in r['source_ids']))) for arm, r in arms.items()}
            rows.append(dict(**case, tasks=groups))
        print(name, case['changed'], case['preserved'], 'matched retrievals complete', flush=True)
    summary = {arm: dict(updated=sum(r['tasks']['changed'][arm]['updated_visible'] for r in rows),
                         independent=sum(r['tasks']['preserved'][arm]['independent_visible'] for r in rows))
               for arm in ARMS}
    write_json(out/'retrieval.json', dict(protocol=plan, cases=rows, summary=summary))
    print('RETRIEVAL', summary, flush=True)


def answer(plan, corpus, out, model, reuse=None):
    retrievals = read_json(reuse or out/'retrieval.json')
    new_settings = {'code_sha256', 'batch_size', 'reused_retrieval_sha256'} if reuse else set()
    pinned = {k: v for k, v in plan.items() if k not in new_settings}
    prior = {k: v for k, v in retrievals['protocol'].items() if k not in new_settings}
    if prior != pinned or (reuse is not None and digest(reuse) != plan['reused_retrieval_sha256']):
        raise ValueError('Registered retrieval differs from the scoring run')
    qa_type, score = author_scorer()
    requests = []
    for case in retrievals['cases']:
        qa = corpus[case['namespace']]['qa']
        for task, items in case['tasks'].items():
            requests.extend(r['context']+'\nQuestion: '+qa[case[task]]['question'] for r in items.values())
    generated = iter(model.generate_many(PROMPT, requests, 72, plan['batch_size']))
    rows = []
    for case in retrievals['cases']:
        qa = corpus[case['namespace']]['qa']
        answers = {}
        for task, items in case['tasks'].items():
            q = qa[case[task]]
            reference = case['expected'] if task == 'changed' else q['answer']
            label = qa_type(question=q['question'], answer=reference, evidence=q['evidence'], category=q['category'])
            answers[task] = {}
            for arm, r in items.items():
                text = next(generated)
                answers[task][arm] = dict(answer=text, f1=score(text, label, False)[1]['f1'])
        rows.append(dict(namespace=case['namespace'], changed=case['changed'], preserved=case['preserved'], answers=answers))
        print(case['namespace'], case['changed'], 'answers', len(rows), '/', len(retrievals['cases']), flush=True)
    summary = {arm: dict(changed_f1=100*mean(r['answers']['changed'][arm]['f1'] for r in rows),
                         preserved_f1=100*mean(r['answers']['preserved'][arm]['f1'] for r in rows),
                         both_exact=sum(all(t[arm]['f1']==1 for t in r['answers'].values()) for r in rows))
               for arm in ARMS}
    write_json(out/'answers.json', dict(protocol=plan, cases=rows, summary=summary,
                                       fresh_calls=model.fresh, fresh_batches=model.fresh_batches))
    print('ANSWERS', summary, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('register', 'retrieve', 'answer'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--encoder', type=Path)
    p.add_argument('--model-dir', type=Path)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--reuse-retrieval', type=Path)
    args = p.parse_args()
    if args.batch_size < 1 or (args.reuse_retrieval is not None and args.action == 'retrieve'):
        p.error('Use a positive batch size and reuse retrieval only when registering or scoring')
    plan, corpus, raw = register(args.output, args.batch_size, args.reuse_retrieval)
    if args.action == 'retrieve':
        retrieve(plan, corpus, raw, args.output, get_encoder(args.encoder))
    elif args.action == 'answer':
        answer(plan, corpus, args.output, DcuModel(args.model_dir, args.output/'answer_receipts'), args.reuse_retrieval)
