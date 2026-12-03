"""Repeat the paired upstream comparison on an unused LoCoMo conversation."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random

from .cli import write_json
from .formation import form_retained_notes, link_memories
from .model_cache import ModelCache, SemanticEncoder
from .official_pilot import ARMS, COMMIT, FROZEN_DB, HASHES, NS, ROOT, SOURCE, digest, read
from .store import Store


BASELINE = ROOT/'runs/official_pilot_40'
SEED = 20261122


def raw_history(sample):
    namespace = sample['sample_id']
    conversation = sample['conversation']
    sessions = sorted((k for k,v in conversation.items() if k.startswith('session_') and isinstance(v,list)),
                      key=lambda k:int(k.split('_')[1]))
    records = []
    for session in sessions:
        for turn in conversation[session]:
            content = f"Speaker {turn['speaker']}says : {turn['text']}"
            if turn.get('blip_caption'):
                content += ' [Image description: '+turn['blip_caption']+']'
            records.append(dict(namespace_id=namespace, interaction_id=turn['dia_id'], session_id=session,
                                turn_id=turn['dia_id'], speaker_id=turn['speaker'], speaker_role='person',
                                content=content, recorded_at=conversation[session+'_date_time'],
                                source_order=len(records), metadata={'original_text':turn['text']}))
    return dict(schema_version=1, description='LoCoMo full conversation, no QA labels in builder input',
                namespaces=[dict(namespace_id=namespace,raw_interactions=records,
                                 memories=[],semantic_edges=[],support_queries=[])])


def initialize(out, namespace):
    out.mkdir(parents=True,exist_ok=True)
    baseline = read(BASELINE/'protocol.json')
    samples = read(SOURCE)
    prepared = {p.parent.name for p in (ROOT/'data/locomo').glob('*/system.json')}
    candidates = []
    for index,sample in enumerate(samples):
        if sample['sample_id'] in prepared:
            continue
        groups = {cat:{} for cat in range(1,6)}
        for i,row in enumerate(sample['qa']):
            groups[row['category']].setdefault(row['question'].strip().casefold(), i)
        if min(map(len,groups.values()))>=8:
            size = sum(len(s['raw_interactions']) for s in raw_history(sample)['namespaces'])
            candidates.append((size,sample['sample_id'],index,groups))
    _, namespace, index, groups = min(c for c in candidates if namespace is None or c[1]==namespace)
    system = out/'system.json'
    dataset = raw_history(samples[index])
    if system.is_file() and read(system)!=dataset:
        raise ValueError('History differs from the frozen replication corpus')
    if not system.exists():
        write_json(system,dataset)
    rng = Random(SEED)
    questions = sorted(i for group in groups.values() for i in rng.sample(list(group.values()),8))
    with Store(FROZEN_DB) as initial:
        config = initial.get_run(NS+'__compact_paired')['config']
    spec = {**baseline, 'namespace':namespace, 'sample_index':index, 'selection_seed':SEED,
            'questions':questions,'previous_questions_excluded':[], 'source_sha256':digest(SOURCE),
            'system_sha256':digest(system),'implementation_commit':COMMIT,'upstream_files':HASHES,'arms':list(ARMS),
            'selection':'Shortest previously unused eligible conversation by utterance count unless selected explicitly. '
                        'Uniform sampling of eight unique question texts per category, with a fixed seed.',
            'interpretation':'One conversation unused for development, with the strategy frozen before evaluation.',
            'models':read(BASELINE/'inference.json')['digests'], 'our_configuration':config,
            'frozen_files':{n:digest(Path(__file__).with_name(n)) for n in
                            ('official_replication.py','formation.py','retrieval.py','reader.py','evidence.py','model_cache.py')}}
    path = out/'protocol.json'
    if path.exists() and read(path)!=spec:
        raise ValueError('Replication protocol changed; use the original code or a new run')
    if not path.exists():
        write_json(path,spec)
    print(namespace, len(dataset['namespaces'][0]['raw_interactions']), Counter(samples[index]['qa'][i]['category'] for i in questions),flush=True)
    return spec


def build(out):
    spec = read(out/'protocol.json')
    ns = spec['namespace']
    system_path = out/'system.json'
    if digest(system_path)!=spec['system_sha256']:
        raise ValueError('Frozen raw input changed')
    manifest = out/'our_build.json'
    path = out/'our_build.sqlite'
    if manifest.is_file():
        if read(manifest)['snapshot_sha256']!=digest(path):
            raise ValueError('Build snapshot differs from manifest')
        return
    cache = ModelCache(max_calls=4000)
    if cache.digests!=spec['models']:
        raise ValueError('Local model versions differ from the protocol')
    facts = read(system_path)
    expected = facts['namespaces'][0]['raw_interactions']
    with Store(path) as store:
        formation = form_retained_notes(store,cache,facts)
        links = link_memories(store,cache,SemanticEncoder(cache),[ns])
        used = Counter(s for node in store.list_nodes(ns) for s in node['source_ids'])
        if set(used)-{r['interaction_id'] for r in expected} or max(used.values(),default=0)>1:
            raise ValueError('Unexpected source-to-note mapping')
        store.create_run(ns+'__compact_paired',ns,'static',spec['our_configuration'])
    write_json(out/'our_build_calls.json',cache.log)
    write_json(manifest,dict(snapshot_sha256=digest(path), system_sha256=spec['system_sha256'],
                             models=cache.digests, formation=formation, links=links,
                             uncovered_sources=[r['interaction_id'] for r in expected if r['interaction_id'] not in used]))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','build','evaluate','report'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--namespace')
    args = parser.parse_args()
    if args.action=='prepare':
        initialize(args.output,args.namespace)
    elif args.action=='build':
        build(args.output)
    elif args.action=='evaluate':
        from .official_pilot import evaluate
        from .official_pilot_report import audit, render_report

        build(args.output)
        evaluate(args.output, protocol=read(args.output/'protocol.json'), system=args.output/'system.json',
                 snapshot=args.output/'our_build.sqlite')
        render_report(args.output,audit(args.output))
    else:
        from .official_pilot_report import audit, render_report

        render_report(args.output,audit(args.output))
