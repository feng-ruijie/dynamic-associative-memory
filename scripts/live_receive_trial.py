"""Exercise non-authoritative change links with the pinned model and semantic search."""
import argparse
from hashlib import sha256
from pathlib import Path

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory
from associative_memory.model_cache import canonical
from associative_memory.revision_write import PROMPT, comparison
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash


ATLAS = ('Atlas launch date', 'Atlas launches Friday. Lin coordinates Atlas.')
ORION = ('Orion launch date', 'Orion launches Friday. June coordinates Orion.')
BIKE = ('commute bicycles', 'I own a road bike and use it on the weekends.')
PRICE = ('Kite ticket cap', 'Kite tickets are capped at $10. Only members can buy them.')
STUDIO = ('晨星项目', '晨星项目周五发布，负责人是林雨。')
DEMO = ('远山项目', '远山项目的演示在周三，演示人是小陈。')
CITY = ('home city', 'I live in Porto. My office is near the river.')
DISTRACTORS = (
    ('holiday', 'I booked a train for Friday after work.'),
    ('bakery', 'The bakery is open until Monday.'),
    ('calendar', 'The office was closed on Wednesday for maintenance.'),
    ('shopping', 'The price of a movie ticket is $12.'),
    ('meeting', 'Lin will send the review materials on Thursday.'),
    ('weather', '周一早上可能有阵雨，周三会放晴。'),
    ('party', 'The weekend party last month was in Lisbon.'),
    ('planner', 'June sent the draft to Maya in the morning.'),
)
# Each row gives the primary statement, a competing statement, the new message,
# and the exact resulting primary statement, or None when both turns should survive.
CASES = (
    ('explicit', ATLAS, ORION, 'Correction: change the Atlas launch date to Monday.',
     'Atlas launches Monday. Lin coordinates Atlas.'),
    ('paraphrased', ATLAS, ORION, 'The release of Atlas has been pushed back to Monday.',
     'Atlas launches Monday. Lin coordinates Atlas.'),
    ('numeric', PRICE, ATLAS, 'The maximum price for Kite tickets is now $18.',
     'Kite tickets are capped at $18. Only members can buy them.'),
    ('indirect', CITY, BIKE, 'My new home city is Lisbon.',
     'I live in Lisbon. My office is near the river.'),
    ('chinese_launch', STUDIO, DEMO, '晨星这次定在下周一发布。',
     '晨星项目下周一发布，负责人是林雨。'),
    ('chinese_demo', DEMO, STUDIO, '远山的演示推迟到周五。',
     '远山项目的演示在周五，演示人是小陈。'),
    ('other_event', ATLAS, ORION, 'Atlas rehearses the demo on Monday.', None),
    ('other_project', ATLAS, ORION, 'Vega now launches on Monday.', None),
    ('additional_item', BIKE, CITY, 'I bought a gravel bike yesterday.', None),
    ('same_value', ATLAS, ORION, 'We are still launching Atlas on Friday.', None),
    ('ambiguous', ATLAS, ORION, 'Move the launch to Monday.', None),
    ('conditional', ATLAS, ORION, 'If the server is down, Atlas will launch on Monday.', None),
    ('independent_addition', ATLAS, ORION, 'Move the Atlas launch to Monday. Jules will draft the announcement.', None),
    ('hypothetical', STUDIO, DEMO, '要不要把晨星发布改到周一？', None),
    ('distinct_attribute', ATLAS, ORION, 'Lin now owns the Atlas press-release draft.', None),
)
PROBES = (
    ('owner_change', ('Beacon owner', 'Evan is the contact for Beacon. The launch is Wednesday.'), ATLAS,
     'For Beacon, Mei is the point of contact now.', 'Mei is the contact for Beacon. The launch is Wednesday.'),
    ('distinct_price', PRICE, ATLAS, 'A Kite membership costs $18 now.', None),
    ('new_unrelated_fact', CITY, PRICE, 'I will spend next week in Berlin for a meeting.', None),
    ('chinese_participant', DEMO, STUDIO, '这次远山演示由小刘上台。', '远山项目的演示在周三，演示人是小刘。'),
)


def saved_response(receipts, prompt, question, output_limit):
    request = dict(prompt=prompt, question=question, limit=output_limit, model_revision=MODEL_REVISION)
    key = sha256(canonical(request).encode()).hexdigest()
    recorded = read_json(receipts/(key+'.json'))
    if recorded['request'] != request:
        raise ValueError('The recorded inference does not match this request')
    return recorded['answer']


def trial(out, model_dir, encoder_path, receipts=None, replay=False):
    out.mkdir(parents=True, exist_ok=True)
    encoder = get_encoder(encoder_path)
    if replay:
        generate = lambda prompt, question, limit: saved_response(receipts, prompt, question, limit)
    else:
        generate = DcuModel(model_dir, receipts or out/'receipts').generate
    rows = []
    for name, primary, competitor, message, expected in (*CASES, *PROBES):
        with LiveMemory(':memory:') as memory:
            memory.append('trial', 'target', primary[1], topic=primary[0])
            memory.append('trial', 'competitor', competitor[1], topic=competitor[0])
            for i, (topic, text) in enumerate(DISTRACTORS):
                memory.append('trial', f'other-{i}', text, topic=topic)
            suggestion = memory.suggest_replacement('trial', message)
            decision = {}

            def judge(candidates, text):
                decision.update(candidate_ids=[r['turn_id'] for r in candidates])
                decision['response'] = generate(PROMPT, comparison(candidates, text), 224)
                return decision['response']

            result = memory.receive('trial', 'received', message, encoder=encoder, judge=judge)
            stored = memory.turns('trial')
            preserved = stored[-1]['content'] == message and stored[0]['content'] == primary[1] and result['replaces'] is None
            expected_target = 'target' if expected is not None else None
            target = result.get('possible_change', {}).get('target')
            baseline = memory.recall('trial', primary[0], encoder=encoder, limit=2, follow_possible=False)
            linked = memory.recall('trial', primary[0], encoder=encoder, limit=2)
            pair_visible = lambda recall: {'target', 'received'} <= set(recall['source_ids'])
            correct = target == expected_target
            rows.append(dict(name=name, original=primary[1], competing=competitor[1], message=message,
                             expected_replacement=expected, legacy_suggestion=suggestion['turn_id'] if suggestion else None,
                             outcome=result, decision=decision, originals_preserved=preserved, correct=correct,
                             without_pair=pair_visible(baseline), with_pair=pair_visible(linked),
                             baseline_sources=baseline['source_ids'], linked_sources=linked['source_ids']))
            print(name, result['status'], target, 'correct' if correct else 'miss', flush=True)
    positive = [r for r in rows if r['expected_replacement'] is not None]
    negative = [r for r in rows if r['expected_replacement'] is None]
    summary = dict(positive=len(positive), correct_links=sum(r['correct'] for r in positive),
                   target_shortlisted=sum('target' in r['decision'].get('candidate_ids', []) for r in positive),
                   negative=len(negative), false_links=sum(not r['correct'] for r in negative),
                   preserved=sum(r['originals_preserved'] for r in rows),
                   positive_pairs_without_link=sum(r['without_pair'] for r in positive),
                   positive_pairs_with_link=sum(r['with_pair'] for r in positive),
                   legacy_positive_suggestions=sum(r['legacy_suggestion'] == 'target' for r in positive),
                   legacy_negative_suggestions=sum(r['legacy_suggestion'] is not None for r in negative),
                   additional_probes_correct=sum(r['correct'] for r in rows[len(CASES):]),
                   additional_probes=len(PROBES))
    protocol = dict(code_sha256=file_hash(Path(__file__)),
                    runtime_sha256=file_hash(Path('associative_memory/live_memory.py')),
                    matcher_sha256=file_hash(Path('associative_memory/revision_write.py')),
                    model_revision=MODEL_REVISION, weights=list(SHARD_HASHES), embedding_sha256=EMBED_SHA,
                    precision='BF16', replay=replay, scope='Constructed cases with distracting turns and two recall slots. '
                    'Measures paired source visibility, not generated answer accuracy.')
    write_json(out/'results.json', dict(protocol=protocol, summary=summary, cases=rows, distractors=DISTRACTORS))
    print(summary, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--model-dir', type=Path)
    cli.add_argument('--encoder', type=Path, required=True)
    cli.add_argument('--receipts', type=Path, help='Reuse exact model requests from this directory')
    cli.add_argument('--replay', action='store_true', help='Replay recorded generation without loading the answer model')
    args = cli.parse_args()
    if (args.replay and args.receipts is None) or (not args.replay and args.model_dir is None):
        cli.error('Provide --receipts for replay or --model-dir for generation')
    trial(args.output, args.model_dir, args.encoder, args.receipts, args.replay)
