"""Prepare a blinded reference-answer review and restore the experimental arms after scoring."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean

from associative_memory.cli import read_json, write_json
from scripts.live_memory_trial import file_hash


LABELS = ('correct', 'incorrect', 'ambiguous')
REVIEW_RULE = (
    'Check the requested facts against the supplied reference. Credit equivalent wording and a concise '
    'yes or no when that fully answers the question. For a change, retain the old and new values in the '
    'correct direction when the question requests both. Mark omissions, contradictions, wrong direction '
    'and Unknown as incorrect. Use ambiguous when the reference does not settle the judgment.'
)


def prepare(source, output, cap, subset='dynamic', arms=()):
    data = read_json(source)
    groups = defaultdict(list)
    for row in data['rows']:
        is_change = row['kind'] == 'dynamic_conflict'
        if (subset == 'dynamic') != is_change or (cap is not None and cap != row['cap']):
            continue
        if 'old_answer' in row:
            key = (row['persona'], str(row.get('session', '')), row['key'])
            duplicates = [('history/standard', row['old_answer'])]
            if 'backward_answer' in row:
                duplicates.extend([('history/backward', row['backward_answer']), ('history/ordered', row['answer'])])
            else:
                duplicates.append(('history/backward', row['answer']))
            reference = row['expected']
        else:
            key = (row['persona'], str(row['session']), row['id'])
            duplicates = [(f"{row['retrieval']}/{row['reader']}", row['answer'])]
            reference = row['reference']
        for arm, text in duplicates:
            if not arms or f"{arm}@{row['cap']}" in arms:
                groups[key].append(dict(arm=arm, cap=row['cap'], text=text, ref=reference, question=row['question']))
    if not groups:
        raise ValueError('The source has no selected questions at this input limit')

    rng = Random(2026121118)
    items, linkage = [], []
    ordered = sorted(groups)
    rng.shuffle(ordered)
    for i, key in enumerate(ordered, 1):
        rows = groups[key]
        if len({(r['cap'], r['arm']) for r in rows}) != len(rows):
            raise ValueError('The same arm occurs twice for a question')
        texts = sorted({r['text'] for r in rows})
        rng.shuffle(texts)
        id_by_text = {text: f'{i}.{j}' for j, text in enumerate(texts, 1)}
        items.append(dict(item=i, question=rows[0]['question'], reference=rows[0]['ref'],
                          replies=[dict(id=id_by_text[t], answer=t) for t in texts]))
        linkage.extend(dict(item=i, id=id_by_text[r['text']], persona=key[0], session=key[1], question_key=key[2],
                            cap=r['cap'], arm=r['arm']) for r in rows)
    output.mkdir(parents=True, exist_ok=True)
    packet = output / 'packet.json'
    write_json(packet, dict(rubric=REVIEW_RULE, items=items))
    write_json(output / 'linkage.json', dict(source_sha256=file_hash(source), packet_sha256=file_hash(packet),
                                             cap=cap if cap is not None else 'both', subset=subset, arms=list(arms), rows=linkage))


def read_packet(output):
    packet, linkage = (read_json(output / name) for name in ('packet.json', 'linkage.json'))
    if file_hash(output / 'packet.json') != linkage['packet_sha256']:
        raise ValueError('The blinded packet changed')
    return packet, linkage


def answer_keys(packet, linkage):
    cases = {}
    for row in linkage['rows']:
        case = (row['persona'], str(row['session']), row['question_key'])
        if cases.setdefault(row['item'], case) != case:
            raise ValueError('A review item refers to more than one case')
    return {reply['id']: (cases[item['item']], item['question'], item['reference'], reply['answer'])
            for item in packet['items'] for reply in item['replies']}


def read_scored(output):
    packet, linkage = read_packet(output)
    decisions = output / 'decisions.json'
    labels = read_json(decisions)
    results = output / 'review_results.json'
    recorded = read_json(results)['protocol']
    if (recorded['decisions_sha256'] != file_hash(decisions)
            or recorded['packet_sha256'] != linkage['packet_sha256']
            or recorded['source_sha256'] != linkage['source_sha256']
            or recorded['rubric'] != packet['rubric']):
        raise ValueError(f'Review differs from its recorded decisions or rubric: {output}')
    keys = answer_keys(packet, linkage)
    if labels.keys() != keys.keys() or any(label not in LABELS for label in labels.values()):
        raise ValueError(f'Review has missing or invalid decisions: {output}')
    return packet['rubric'], linkage, labels, keys


def seed(output, prior_reviews):
    """Reuse judgments for the same full reply, reference, question, and case."""
    packet, linkage = read_packet(output)
    prior_labels = defaultdict(set)
    evidence = []
    for source in prior_reviews:
        rubric, _, labels, keys = read_scored(source)
        if rubric != packet['rubric']:
            raise ValueError(f'Prior review uses a different rubric: {source}')
        for answer_id, label in labels.items():
            prior_labels[keys[answer_id]].add(label)
        evidence.append(dict(review=str(source), result_sha256=file_hash(source / 'review_results.json')))

    keys = answer_keys(packet, linkage)
    draft = {answer_id: next(iter(prior_labels[key])) for answer_id, key in keys.items()
             if len(prior_labels.get(key, ())) == 1}
    remaining = []
    for item in packet['items']:
        replies = [reply for reply in item['replies'] if reply['id'] not in draft]
        if replies:
            remaining.append(dict(item, replies=replies))
    write_json(output / 'reused_decisions.json', draft)
    write_json(output / 'remaining.json', dict(rubric=packet['rubric'], items=remaining, sources=evidence,
               packet_sha256=linkage['packet_sha256'], reused=len(draft), distinct_answers=len(keys)))
    print(f'{len(draft)} judgments reused, {len(keys) - len(draft)} distinct replies pending.')


def score(output, decisions):
    packet, linkage = read_packet(output)
    judgments = read_json(decisions)
    known_ids = {reply['id'] for item in packet['items'] for reply in item['replies']}
    if judgments.keys() != known_ids or any(value not in LABELS for value in judgments.values()):
        raise ValueError('Expected one admissible judgment for each distinct reply')
    rows = [dict(row, label=judgments[row['id']]) for row in linkage['rows']]
    results = defaultdict(list)
    for row in rows:
        arm = f"{row['arm']}@{row['cap']}" if linkage['cap'] == 'both' else row['arm']
        results[arm].append(row['label'])
    summary = {arm: dict(n=len(values), **{label:values.count(label) for label in LABELS})
               for arm, values in sorted(results.items())}
    write_json(output / 'review_results.json', dict(protocol=dict(source_sha256=linkage['source_sha256'],
               cap=linkage['cap'], packet_sha256=linkage['packet_sha256'], decisions_sha256=file_hash(decisions),
               subset=linkage.get('subset', 'dynamic'), rubric=packet['rubric'],
               reviewer='Codex reviewing anonymized replies against dataset references'),
               summary=summary, rows=rows))
    print(summary)


def paired(output, source, reviews, baselines):
    """Compare accuracy and actual input on the same reviewed questions."""
    sha = file_hash(source)
    registered = {}
    for row in read_json(source)['rows']:
        if 'old_answer' in row:
            continue
        case = (row['persona'], str(row['session']), row['id'])
        arm = f"{row['retrieval']}/{row['reader']}@{row['cap']}"
        if (arm, case) in registered:
            raise ValueError('The answer source has duplicate comparison rows')
        registered[arm, case] = row

    scored = defaultdict(dict)
    files = []
    for review in reviews:
        rubric, linkage, labels, keys = read_scored(review)
        if rubric != REVIEW_RULE or linkage['source_sha256'] != sha:
            raise ValueError(f'Review uses a different answer source or rubric: {review}')
        for link in linkage['rows']:
            case, question, reference, answer = keys[link['id']]
            arm = f"{link['arm']}@{link['cap']}"
            entry = registered[arm, case]
            if (entry['question'], entry['reference'], entry['answer']) != (question, reference, answer):
                raise ValueError('A reviewed reply differs from its source answer')
            label = labels[link['id']]
            if scored[arm].setdefault(case, label) != label:
                raise ValueError('Earlier reviews disagree on an answer in this arm')
        files.append(dict(path=str(review), result_sha256=file_hash(review / 'review_results.json')))

    results = []
    for baseline in baselines:
        if baseline not in scored:
            raise ValueError(f'Baseline lacks judgments: {baseline}')
        control = scored[baseline]
        for arm, judgments in sorted(scored.items()):
            if arm == baseline:
                continue
            if control.keys() != judgments.keys():
                raise ValueError(f'{arm} and {baseline} must cover the same reviewed questions')
            groups = defaultdict(list)
            for case, before in control.items():
                old, new = registered[baseline, case], registered[arm, case]
                row = (before, judgments[case], old.get('total_query_input', old['input_tokens']),
                       new.get('total_query_input', new['input_tokens']))
                groups['all'].append(row)
                groups[old['kind']].append(row)
            for kind, rows in sorted(groups.items()):
                transitions = Counter((before, after) for before, after, _, _ in rows)
                results.append(dict(
                    baseline=baseline, arm=arm, kind=kind, n=len(rows),
                    baseline_correct=sum(before == 'correct' for before, _, _, _ in rows),
                    correct=sum(after == 'correct' for _, after, _, _ in rows),
                    gained=sum(before != 'correct' and after == 'correct' for before, after, _, _ in rows),
                    lost=sum(before == 'correct' and after != 'correct' for before, after, _, _ in rows),
                    baseline_mean_query_input=mean(old for _, _, old, _ in rows),
                    mean_query_input=mean(new for _, _, _, new in rows),
                    transitions=[dict(before=before, after=after, n=n) for (before, after), n in sorted(transitions.items())],
                ))
    output.mkdir(parents=True, exist_ok=True)
    report = output / 'paired_review.json'
    write_json(report, dict(source_sha256=sha, reviews=files, results=results))
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    phases = parser.add_subparsers(dest='phase', required=True)
    start = phases.add_parser('prepare')
    start.add_argument('--source', type=Path, required=True)
    start.add_argument('--cap', choices=('600', '1400', 'both'), required=True)
    start.add_argument('--subset', choices=('dynamic', 'other'), default='dynamic')
    start.add_argument('--arm', action='append', default=[], help='Select a retrieval/reader@cap combination')
    reuse = phases.add_parser('seed')
    reuse.add_argument('--prior', type=Path, action='append', required=True)
    finish = phases.add_parser('score')
    finish.add_argument('--decisions', type=Path, required=True)
    pairs = phases.add_parser('paired')
    pairs.add_argument('--source', type=Path, required=True)
    pairs.add_argument('--review', type=Path, action='append', required=True)
    pairs.add_argument('--baseline', action='append', required=True)
    args = parser.parse_args()
    if args.phase == 'prepare':
        prepare(args.source, args.output, int(args.cap) if args.cap != 'both' else None, args.subset, args.arm)
    elif args.phase == 'seed':
        seed(args.output, args.prior)
    elif args.phase == 'paired':
        paired(args.output, args.source, args.review, args.baseline)
    else:
        score(args.output, args.decisions)
