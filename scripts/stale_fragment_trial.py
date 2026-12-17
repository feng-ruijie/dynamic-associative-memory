"""Measure fragment review flags on real compound statements with no new value yet."""
import argparse
import re
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory
from associative_memory.official_pilot import SOURCE, digest
from associative_memory.official_pilot_report import author_scorer
from associative_memory.official_replication import raw_history
from associative_memory.reader import is_refusal
from scripts.confirmed_history_trial import get_encoder
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash


ARMS = ('unmarked', 'whole_turn_mask', 'fragment_label', 'fragment_mask')
PROMPT = ('Answer from the current verified conversation excerpts. Any [unverified] placeholder or '
          '[unverified: ...] span is pending review. Other words in the turn are still usable. '
          'When the queried value is not supported by verified text, answer Unknown. Give only a short answer.')
CAUTIOUS = re.compile(r'\b(?:unverified|under review|not confirmed|pending confirmation|uncertain)\b', re.I)
LIMIT = 6
BUDGET = 6000


def register(out, source_protocol):
    prior = read_json(source_protocol)
    if prior['source_sha256'] != digest(SOURCE):
        raise ValueError('The pinned LoCoMo corpus changed')
    cases = [{k: c[k] for k in ('namespace','changed','preserved','source_id','old_quote','independent_quote')}
             for c in prior['cases']]
    plan = dict(cases=cases, arms=list(ARMS), source_sha256=digest(SOURCE),
                previous_protocol_sha256=digest(source_protocol), code_sha256=file_hash(Path(__file__)),
                memory_sha256=file_hash(Path(__file__).parents[1]/'associative_memory/live_memory.py'),
                prompt=PROMPT, model_revision=MODEL_REVISION, weight_shas=list(SHARD_HASHES), precision='BF16',
                limit=LIMIT, byte_budget=BUDGET, batch_size=8,
                scope='Original LoCoMo questions and statements. A simulated user requests review of a fragment '
                'without providing a new value. Evaluate cautious replies about that fragment and recall of '
                'the independent fact. The unmarked control ignores flags that were applied at the same time.')
    out.mkdir(parents=True, exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed) != plan:
        raise ValueError('Review experiment registration changed')
    if not fixed.exists():
        write_json(fixed, plan)
    print(len(cases), 'real compound statements under four review conditions', flush=True)
    return plan


def retrieve(plan, corpus, out, encoder):
    raw = {n: raw_history(corpus[n])['namespaces'][0]['raw_interactions'] for n in {c['namespace'] for c in plan['cases']}}
    for name in sorted(raw):
        encoder.encode_many(['\n'+r['content'] for r in raw[name]])
    rows = []
    for case in plan['cases']:
        namespace = case['namespace']
        target = case['source_id']
        questions = corpus[namespace]['qa']
        inputs = raw[namespace]
        original = next(r['content'] for r in inputs if r['interaction_id'] == target)
        tasks = {}
        with LiveMemory(':memory:') as part, LiveMemory(':memory:') as whole:
            for turn in inputs:
                cutoff = part.append(namespace, turn['interaction_id'], turn['content'])
                whole.append(namespace, turn['interaction_id'], turn['content'])
            marked = part.mark(namespace, 'review-event', target, case['old_quote'])
            other_marked = whole.mark(namespace, 'review-event', target, original)
            part.mark(namespace, 'confirm-event', target, case['old_quote'], state='confirmed')
            for task in ('changed','preserved'):
                question = questions[case[task]]['question']
                settings = dict(encoder=encoder, limit=LIMIT, budget_bytes=BUDGET)
                before = part.recall(namespace, question, as_of=cutoff, **settings)
                cases = dict(unmarked=part.recall(namespace, question, as_of=marked, uncertainty='ignore', **settings),
                             whole_turn_mask=whole.recall(namespace, question, as_of=other_marked, **settings),
                             fragment_label=part.recall(namespace, question, as_of=marked, uncertainty='annotate', **settings),
                             fragment_mask=part.recall(namespace, question, as_of=marked, **settings))
                resolved = part.recall(namespace, question, **settings)
                history = part.recall(namespace, question, view='history', as_of=marked, **settings)
                before_history = part.recall(namespace, question, view='history', as_of=cutoff, **settings)
                if (any(x['context_hash'] != before['context_hash'] for x in (cases['unmarked'], resolved))
                        or history['context_hash'] != before_history['context_hash']):
                    raise ValueError('Review, clearance, or history changed unreviewed evidence')
                tasks[task] = {arm: dict(context=r['context'], sources=r['source_ids'],
                    target_visible=target in r['source_ids'],
                    old_literal=case['old_quote'].casefold() in r['context'].casefold(),
                    retained_literal=case['independent_quote'].casefold() in r['context'].casefold())
                    for arm,r in cases.items()}
        rows.append(dict(**case, review_sequence=marked, tasks=tasks))
        print(namespace, case['changed'], case['preserved'], 'review and clearance verified', flush=True)
    write_json(out/'retrieval.json', dict(protocol=plan, cases=rows))


def answer(plan, corpus, out, model):
    saved = read_json(out/'retrieval.json')
    if saved['protocol'] != plan:
        raise ValueError('Review retrieval uses a different protocol')
    qa_type, score = author_scorer()
    requests = []
    for case in saved['cases']:
        qa = corpus[case['namespace']]['qa']
        for task, items in case['tasks'].items():
            requests.extend(r['context']+'\nQuestion: '+qa[case[task]]['question'] for r in items.values())
    answers = iter(model.generate_many(PROMPT, requests, 64, plan['batch_size']))
    rows = []
    for case in saved['cases']:
        qa = corpus[case['namespace']]['qa']
        compared = {}
        for task, items in case['tasks'].items():
            q = qa[case[task]]
            label = qa_type(question=q['question'], answer=q['answer'], category=q['category'], evidence=q['evidence'])
            compared[task] = {}
            for arm, r in items.items():
                response = next(answers)
                cautious = is_refusal(response) or CAUTIOUS.search(response) is not None
                f1 = score(response, label, False)[1]['f1']
                compared[task][arm] = dict(answer=response, f1=f1, cautious=cautious,
                                           confident_old=f1 >= .75 and not cautious, target_visible=r['target_visible'])
        rows.append(dict(namespace=case['namespace'], changed=case['changed'], preserved=case['preserved'], answers=compared))
    summary = {}
    for group, subset in (('all',rows),('original_source_retrieved',[r for r in rows if
            r['answers']['changed']['unmarked']['target_visible']])):
        summary[group] = {}
        for arm in ARMS:
            summary[group][arm] = dict(n=len(subset), cautious=sum(r['answers']['changed'][arm]['cautious'] for r in subset),
                confident_old=sum(r['answers']['changed'][arm]['confident_old'] for r in subset),
                retained_f1=100*mean(r['answers']['preserved'][arm]['f1'] for r in subset) if subset else None)
    write_json(out/'answers.json', dict(protocol=plan, cases=rows, summary=summary, fresh_calls=model.fresh,
                                       fresh_batches=model.fresh_batches))
    print(summary, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('register','retrieve','answer'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--source-protocol', type=Path, required=True)
    p.add_argument('--encoder', type=Path)
    p.add_argument('--model-dir', type=Path)
    args = p.parse_args()
    plan = register(args.output, args.source_protocol)
    corpus = {scene['sample_id']:scene for scene in read_json(SOURCE)}
    if args.action == 'retrieve':
        retrieve(plan, corpus, args.output, get_encoder(args.encoder))
    elif args.action == 'answer':
        answer(plan, corpus, args.output, DcuModel(args.model_dir, args.output/'receipts'))
