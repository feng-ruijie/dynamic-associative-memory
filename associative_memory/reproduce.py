"""Verify published results and rebuild archived evaluation inputs from LoCoMo."""
import argparse
from collections import Counter
from hashlib import sha256
from math import isclose
from pathlib import Path

from .cli import read_json, write_json
from .model_cache import ROOT
from .official_pilot import ARMS, SOURCE, SYSTEM, digest
from .official_pilot_report import author_scorer, paired
from .official_replication import raw_history
from .official_replication_summary import counts
from .reader import is_refusal
from .store import Store


BUNDLE = ROOT / 'benchmarks/reproduction'
PROTOCOLS = ROOT / 'benchmarks/locomo'
DIALOGUES = ('conv-26', 'conv-49', 'conv-42')


def matching_system(data, expected):
    """Recover the registered JSON bytes even when replayed on a different OS."""
    import json

    lf = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    for content in (lf, lf.replace(b'\n', b'\r\n')):
        if sha256(content).hexdigest() == expected:
            return content
    raise ValueError('Regenerated dialogue bytes differ from the registered input')


def corpus_sample(protocol):
    if digest(SOURCE) != protocol['source_sha256']:
        raise ValueError('LoCoMo does not match the published dataset checksum')
    sample = read_json(SOURCE)[protocol['sample_index']]
    if sample['sample_id'] != protocol['namespace']:
        raise ValueError('LoCoMo dialogue differs from the published protocol')
    return sample


def verify_bundle(rescore=False):
    manifest = read_json(BUNDLE / 'manifest.json')
    for name, expected in manifest['files'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Checksum mismatch: {name}')
    summary = read_json(PROTOCOLS / 'three_dialogues.json')
    total = []
    for namespace in DIALOGUES:
        protocol = read_json(PROTOCOLS / (namespace + '.json'))
        path = BUNDLE / namespace
        rows = read_json(path / 'questions.json')
        config = read_json(path / 'configuration.json')
        if ([r['index'] for r in rows] != protocol['questions']
                or Counter(r['category'] for r in rows) != {c: 8 for c in range(1, 6)}
                or config['models'] != summary['model_digests']
                or config['retrieval']['budget_tokens'] != protocol['our_memory_budget']):
            raise ValueError(f'Mismatched answers, settings or sample: {namespace}')
        if rescore:
            rescore_dialogue(protocol, rows)
        for arm in ARMS:
            if counts(rows, arm) != summary['by_dialogue'][namespace]['methods'][arm]:
                raise ValueError(f'Dialogue score differs: {namespace}/{arm}')
        expected = summary['by_dialogue'][namespace]['paired_effect']
        actual = paired(rows, 'ours', {1, 2, 3, 4})
        interval = 'within_conversation_bootstrap_95'
        if (any(actual[k] != expected[k] for k in ('n', 'wins', 'ties', 'losses'))
                or not isclose(actual['delta_points'], expected['delta_points'], abs_tol=1e-10)
                or len(actual[interval]) != len(expected[interval])
                or any(not isclose(a, b, abs_tol=1e-10) for a, b in zip(actual[interval], expected[interval]))):
            raise ValueError(f'Paired score differs: {namespace}')
        total.extend(rows)
    for arm in ARMS:
        result = counts(total, arm)
        if result != summary['overall'][arm]:
            raise ValueError(f'Combined score differs: {arm}')
        print(f"{arm}: all={result['all_f1']:.2f} answerable={result['answerable_f1']:.2f} "
              f"trap_rejections={result['adversarial_correct']}/{result['adversarial_n']}")
    print(f"Verified {len(total)} questions, {len(total) * len(ARMS)} answers, "
          f"and {len(manifest['files'])} file checksums.")
    if rescore:
        print('Rescored every archived answer with the pinned A-MEM scorer and LoCoMo labels.')


def rescore_dialogue(protocol, rows):
    sample = corpus_sample(protocol)
    raw = raw_history(sample)['namespaces'][0]['raw_interactions']
    known = {r['interaction_id'] for r in raw}
    qa_class, score = author_scorer()
    for row in rows:
        question = sample['qa'][row['index']]
        if row['category'] != question['category']:
            raise ValueError('Archived category differs from the source question')
        gold = set(question['evidence'])
        label = qa_class(question=question['question'], category=row['category'], evidence=question['evidence'],
                         answer=question.get('answer'), adversarial_answer=question.get('adversarial_answer'))
        for arm in ARMS:
            value = row[arm]
            _, metrics = score(value['answer'], label, False)
            _, legacy = score(value['answer'], label, True)
            recall = len(gold & set(value['source_ids'])) / len(gold) if gold and gold <= known and row['category'] != 5 else None
            if (value['f1'] != metrics['f1'] or value['legacy_f1'] != legacy['f1']
                    or value['adversarial_correct'] != metrics.get('adversarial_correct')
                    or value['evidence_recall'] != recall or value['refusal_like'] != is_refusal(value['answer'])):
                raise ValueError(f"Recorded score differs: {protocol['namespace']}/{row['index']}/{arm}")


def store_fixed(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f'Replay input already exists with different bytes: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def prepare(namespace, out):
    protocol_path = PROTOCOLS / (namespace + '.json')
    protocol = read_json(protocol_path)
    data = raw_history(corpus_sample(protocol))
    system = matching_system(data, protocol['system_sha256'])
    path = BUNDLE / namespace
    cfg = read_json(path / 'configuration.json')
    graph = read_json(path / 'memory_graph.json')
    raw = {r['interaction_id']: r for r in data['namespaces'][0]['raw_interactions']}
    database = out / 'our_build.sqlite'
    run_id = cfg['run_id']

    store_fixed(out / 'protocol.json', protocol_path.read_bytes())
    store_fixed(out / 'system.json', system)
    if namespace == 'conv-26':
        # The original pilot audit reads this canonical source path.
        store_fixed(SYSTEM, system)
    if not database.exists():
        with Store(':memory:') as store:
            for record in raw.values():
                store.add_raw(record)
            for note in graph['notes']:
                source, = note['source_ids']
                content = raw[source]['content']
                store.add_node(dict(note, content=content, source_quotes=[content]))
            for edge in graph['edges']:
                store.add_semantic_edge(edge)
            store.create_run(run_id, namespace, 'static', cfg['retrieval'])
            if store.state_hash(namespace, run_id) != graph['state_sha256']:
                raise ValueError('Restored memory graph differs from the original logical state')
            store.backup(database)
    with Store(database) as store:
        if store.state_hash(namespace, run_id) != graph['state_sha256']:
            raise ValueError('Replay database differs from the published memory graph')
    verified = dict(snapshot_sha256=digest(database), system_sha256=digest(out / 'system.json'), models=cfg['models'])
    manifest = out / 'our_build.json'
    if manifest.exists():
        existing = read_json(manifest)
        if any(existing.get(k) != v for k, v in verified.items()):
            raise ValueError('Local build manifest does not describe the restored graph')
    else:
        write_json(manifest, dict(**verified, restored_state_sha256=graph['state_sha256'],
                   formation=graph['formation'], links={namespace: len(graph['edges'])}, uncovered_sources=[]))
    print(f'{namespace}: {len(raw)} source turns, {len(graph["notes"])} notes and {len(graph["edges"])} edges verified.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    verify = actions.add_parser('verify', help='Check file hashes and recompute the published comparison')
    verify.add_argument('--rescore', action='store_true', help='Also score each answer using the pinned source and scorer')
    replay = actions.add_parser('prepare', help='Restore a registered evaluation and its original memory graph')
    replay.add_argument('--namespace', choices=DIALOGUES, required=True)
    replay.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'verify':
        verify_bundle(args.rescore)
    else:
        prepare(args.namespace, args.output)


if __name__ == '__main__':
    main()
