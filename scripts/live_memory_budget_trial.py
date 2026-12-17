"""Stress-test revision filtering and guarded suggestions on a held-out timeline."""
import argparse
import re
from contextlib import ExitStack
from pathlib import Path

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory
from scripts.live_memory_trial import ANSWER_PROMPT, DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash


ARMS = ('append_only', 'topic_only', 'explicit_revision', 'guarded_revision')
LIMITS = (2, 6)
TASKS = (
    ('Marble pickup', '13:15', '17:40', 'Gate 14'),
    ('Pine delivery', '10:45', '12:35', 'Gate 23'),
    ('Quartz collection', '14:50', '16:20', 'Gate 11'),
    ('River dispatch', '11:10', '18:25', 'Gate 15'),
    ('Slate pickup', '12:05', '19:15', 'Gate 21'),
    ('Tide delivery', '16:30', '17:05', 'Gate 24'),
    ('Umber collection', '12:40', '15:55', 'Gate 18'),
    ('Vale dispatch', '10:35', '14:20', 'Gate 16'),
)


def fixture():
    cases = []
    for index, (name, old, new, gate) in enumerate(TASKS):
        topic = name + ' pickup time'
        sentence = (f'Please revise the pickup time for {name} to {new}.' if index % 2 else
                    f'Change the pickup time in the previous plan to {new}.')
        cases.append(dict(id=f'h{index+1:02}', name=name, topic=topic, old=old, new=new, gate=gate,
            question=f'For {name}, what is the current pickup time and gate? Give the time as HH:MM and include the gate.',
            turns=[dict(id='a1', topic=name + ' packaging', text=f'For {name}, use the returnable blue crates.'),
                   dict(id='a2', topic=name + ' gate', text=f'Use {gate} for the {name} pickup.'),
                   dict(id='a3', topic=topic, text=f'The current pickup time for {name} is {old}. '
                                   f'The time for {name} pickup on the schedule is {old}.'),
                   dict(id='a4', topic='', text=sentence),
                   dict(id='a5', topic=topic, text=f'What if we switched the pickup time for {name} to {old}? '
                                   'This is a hypothetical suggestion; the confirmed pickup time is unchanged.')]))
    return cases


def make_plan(out):
    plan = dict(arm_order=list(ARMS), context_turn_limits=list(LIMITS), budget_bytes=1800, tasks=fixture(),
                model_revision=MODEL_REVISION, weights=list(SHARD_HASHES), code_sha256=file_hash(Path(__file__)),
                memory_sha256=file_hash(Path(__file__).parents[1] / 'associative_memory/live_memory.py'),
                scope='Held-out synthetic dual-fact questions under a tight and a roomy retrieval cap. '
                'The correction targets were fixed before the model answered. Suggestions are applied '
                'automatically in this experimental arm only; the public CLI presents them for review.')
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'protocol.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('Registered pressure test changed')
    if not path.exists():
        write_json(path, plan)
    return plan


def has_value(answer, value):
    return re.search(r'(?<!\w)' + re.escape(value.casefold()) + r'(?!\w)', answer.casefold()) is not None


def evaluate(model, plan):
    rows = []
    suggestions = []
    with ExitStack() as stack:
        memories = {arm: stack.enter_context(LiveMemory(':memory:')) for arm in ARMS}
        for case in plan['tasks']:
            namespace = case['id']
            guard = memories['guarded_revision']
            for turn in case['turns']:
                target = 'a3' if turn['id'] == 'a4' else None
                proposed = guard.suggest_replacement(namespace, turn['text'], topic=turn['topic'])
                guess = proposed['turn_id'] if proposed else None
                suggestions.append(dict(case=namespace, turn=turn['id'], expected=target, suggested=guess))
                cutoffs = {}
                for arm, memory in memories.items():
                    replaces = target if arm == 'explicit_revision' else guess if arm == 'guarded_revision' else None
                    topic = case['topic'] if arm == 'topic_only' and turn['id'] == 'a4' else turn['topic']
                    cutoffs[arm] = memory.append(namespace, turn['id'], turn['text'], topic=topic, replaces=replaces)
                if len(set(cutoffs.values())) != 1:
                    raise ValueError('Comparison arms have different turn numbers')
                if turn['id'] not in ('a4', 'a5'):
                    continue
                for limit in LIMITS:
                    compared = {}
                    for arm, memory in memories.items():
                        recall = memory.recall(namespace, case['question'], limit=limit, budget_bytes=plan['budget_bytes'])
                        answer = model.generate(ANSWER_PROMPT, recall['context'] + '\nQuestion: ' + case['question'], 40)
                        ids = recall['source_ids']
                        compared[arm] = dict(answer=answer, sources=ids, context_hash=recall['context_hash'],
                            both_answers=has_value(answer, case['new']) and has_value(answer, case['gate'])
                            and not has_value(answer, case['old']),
                            both_sources={'a2', 'a4'} <= set(ids), stale='a3' in ids)
                    rows.append(dict(case=namespace, checkpoint=turn['id'], limit=limit, arms=compared))
            print(namespace, 'two budgets tested;', model.fresh, 'new calls', flush=True)
    return rows, suggestions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model-dir', type=Path)
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    plan = make_plan(args.output)
    print(len(plan['tasks']), 'held-out two-fact scenes at two checkpoints and two retrieval caps', flush=True)
    if args.prepare_only:
        return
    model = DcuModel(args.model_dir, args.output / 'receipts')
    rows, suggestions = evaluate(model, plan)
    summary = {}
    for limit in LIMITS:
        subset = [r for r in rows if r['limit'] == limit]
        summary[str(limit)] = {arm: dict(n=len(subset), **{k: sum(r['arms'][arm][k] for r in subset)
                               for k in ('both_answers', 'both_sources', 'stale')}) for arm in ARMS}
    correction = dict(positives=sum(s['expected'] is not None for s in suggestions),
                      correct=sum(s['expected'] is not None and s['expected'] == s['suggested'] for s in suggestions),
                      wrong=sum(s['suggested'] and s['suggested'] != s['expected'] for s in suggestions
                                if s['suggested'] is not None))
    write_json(args.output / 'scores.json', dict(protocol=plan, summary=summary, cases=rows,
               suggestions=suggestions, correction=correction, fresh_calls=model.fresh))
    print(summary, correction, flush=True)


if __name__ == '__main__':
    main()
