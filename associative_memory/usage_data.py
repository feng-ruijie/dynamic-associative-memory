"""Prepare separate inputs for construction, simulated use, and offline scoring."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from .cli import ROOT, read_json, write_json
from .formation import form_retained_notes, link_memories
from .model_cache import ModelCache, SemanticEncoder
from .store import Store


DATA = ROOT / 'data/usage_study'
ORDERS = ((0, 1, 2, 3), (2, 0, 3, 1), (3, 2, 1, 0))
CHRONOLOGY = (1, 4, 7, 2, 5, 8, 3, 6, 9, 10)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def prepare(folder):
    lines = [s for s in (folder / 'scenarios.txt').read_text(encoding='utf-8').splitlines()
             if not s.startswith('#')]
    facts, supports, diagnostic, labels = [], {}, {}, {}
    groups = Counter()
    for block in '\n'.join(lines).strip().split('\n\n'):
        header, raw, earlier, later = [s.split(' | ') for s in block.splitlines()]
        ns, split, condition = header
        if ns in labels or len(raw) != 10 or len(earlier) != 4 or len(later) != 2:
            raise ValueError(f'Invalid scenario {ns}')
        groups[split, condition] += 1
        utterances = [s.partition('~') for s in raw]
        ids = [f'r{i:02}' for i in range(1, 11)]
        records = []
        for order, position in enumerate(CHRONOLOGY):
            records.append(dict(namespace_id=ns, interaction_id=ids[position-1],
                                session_id=f's{order//2+1}', speaker_id='我', speaker_role='user',
                                source_order=order, recorded_at=f'2026-01-{order//2+1:02}',
                                content=utterances[position-1][0]))
        facts.append(dict(namespace_id=ns, raw_interactions=records))
        supports[ns] = earlier
        tags = {tag for _, _, tag in utterances if tag}
        entities = [{tag for tag in tags if tag == annotated or tag in content}
                    for content, _, annotated in utterances]
        diagnostic[ns] = [[ids[a], ids[b]] for a, b in combinations(range(10), 2)
                          if entities[a] & entities[b]]
        questions = []
        for i, example in enumerate(later):
            q, refs, answer = example.split(' / ')
            evidence = [f'r{int(x):02}' for x in refs.split(',')]
            if len(set(evidence)) != len(evidence) or not set(evidence) <= set(ids) or not answer:
                raise ValueError(f'Invalid labels {ns}/{q}')
            questions.append(dict(id=f'{ns}-{i+1}', question=q, evidence=evidence, answer=answer))
        if len(set(earlier + [q['question'] for q in questions])) != 6:
            raise ValueError(f'Duplicate question in {ns}')
        labels[ns] = dict(split=split, condition=condition, questions=questions)
    expected = {(s, c): n for s, n in [('dev', 2), ('test', 6)]
                for c in ('continuity', 'shift', 'distraction')}
    if groups != expected:
        raise ValueError(f'Unbalanced groups {groups}')
    for name, value in [('facts', dict(namespaces=facts)), ('supports', supports),
                        ('annotated_graph', diagnostic), ('labels', labels)]:
        write_json(folder / (name+'.json'), value)


def build(folder, out):
    out.mkdir(parents=True, exist_ok=False)
    cache = ModelCache()
    inputs = {name: digest(folder / name) for name in
              ('scenarios.txt', 'facts.json', 'supports.json', 'annotated_graph.json', 'labels.json')}
    facts = read_json(folder / 'facts.json')
    names = [s['namespace_id'] for s in facts['namespaces']]
    with Store(out / 'automatic.sqlite') as auto:
        formation = form_retained_notes(auto, cache, facts)
        links = link_memories(auto, cache, SemanticEncoder(cache), names)
        manual = read_json(folder / 'annotated_graph.json')
        with Store(out / 'annotated.sqlite') as diag:
            for ns in names:
                for raw in auto.list_raw(ns):
                    diag.add_raw(raw)
                nodes = auto.list_nodes(ns)
                for node in nodes:
                    diag.add_node(node)
                by_source = {n['source_ids'][0]: n['memory_id'] for n in nodes}
                for a, b in manual[ns]:
                    diag.add_semantic_edge(dict(namespace_id=ns, node_lo=by_source[a], node_hi=by_source[b],
                                               relation_type='same_entity', semantic_score=0.9, evidence_ids=[a,b],
                                               builder_version='annotated-entity-v1'))
                if diag.list_nodes(ns) != nodes or len(nodes) != 10:
                    raise ValueError(f'Shared source-bearing nodes differ in {ns}')
    write_json(out / 'build.json', dict(models=cache.digests, inputs=inputs, formation=formation,
               automatic_links=links, annotated_links={k:len(v) for k,v in manual.items()},
               snapshots={g:digest(out / (g+'.sqlite')) for g in ('automatic','annotated')}))
    write_json(out / 'construction_calls.json', cache.log)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare','build'])
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output', type=Path, required=False)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.data)
    elif args.output is None:
        parser.error('build requires --output')
    else:
        build(args.data, args.output)
