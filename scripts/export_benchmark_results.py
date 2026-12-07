"""Export the frozen comparison and selected follow-up results for publication."""
from hashlib import sha256
from pathlib import Path

from associative_memory.cli import read_json, write_json
from associative_memory.model_cache import ROOT
from associative_memory.official_pilot import ARMS, FROZEN_DB, SOURCE, digest
from associative_memory.official_replication_summary import load_verified
from associative_memory.reproduce import BUNDLE, PROTOCOLS
from associative_memory.store import Store


RUNS = ROOT / 'runs'
DIALOGUES = (
    ('official_pilot_40', FROZEN_DB),
    ('official_replication_49', RUNS / 'official_replication_49/our_build.sqlite'),
    ('official_replication_42', RUNS / 'official_replication_42/our_build.sqlite'),
)
EXPERIMENTS = {
    'screened-graph-cold': 'screened_graph_cold_conv50/scores.json',
    'cold-content-links': 'cold_content_link_ablation_conv50/scores.json',
    'cited-feedback': 'cold_cited_feedback_conv50/recall.json',
    'cited-feedback-opportunity': 'cold_cited_feedback_conv50/support_exposure_ceiling.json',
    'choice-quote-gate': 'choice_quote_gate/scores.json',
    'choice-format': 'choice_format_conv42/scores.json',
    'content-link-screen': 'content_link_screen_conv42/scores.json',
    'history-candidate-answers': 'history_candidate_answers/scores.json',
}


def view(value):
    """Keep generated outputs and IDs without redistributing dialogue turns or prompts."""
    if isinstance(value, dict):
        return {k: v if k in ('protocol', 'registration') else view(v) for k, v in value.items() if k not in {
            'context', 'prompt', 'question', 'reference', 'candidate', 'options', 'quote', 'answer_options',
        }}
    if isinstance(value, list):
        return [view(v) for v in value]
    return value


def export_dialogue(run, database, corpus, summary):
    protocol, inference, scores = load_verified(run, corpus)
    namespace = protocol['namespace']
    source_protocol = PROTOCOLS / (namespace + '.json')
    registered = summary['by_dialogue'][namespace]
    if (digest(source_protocol) != registered['protocol_sha256']
            or read_json(source_protocol) != protocol
            or digest(run / 'scores.json') != registered['scores_sha256']):
        raise ValueError(f'Original comparison changed: {namespace}')
    run_id = namespace + '__compact_paired'
    with Store(database) as store:
        raw = {r['interaction_id']: r['content'] for r in store.list_raw(namespace)}
        config = store.get_run(run_id)['config']
        graph = dict(state_sha256=store.state_hash(namespace, run_id),
                     original_database_sha256=digest(database), edges=store.list_semantic_edges(namespace), notes=[])
        for entry in store.list_nodes(namespace):
            source, = entry['source_ids']
            if entry['content'] != raw[source] or entry['source_quotes'] != [raw[source]]:
                raise ValueError('Cannot reconstruct a note from its official data source')
            graph['notes'].append({k: v for k, v in entry.items() if k not in ('content', 'source_quotes')})
    graph['formation'] = scores.get('our_build', {}).get('formation', [])
    out = BUNDLE / namespace
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'memory_graph.json', graph)
    write_json(out / 'configuration.json', dict(namespace=namespace, run_id=run_id, retrieval=config,
               models=inference['digests'], generation={k: protocol[k] for k in (
                   'generator', 'think', 'server_context', 'answer_temperature', 'choice_temperature')},
               author={k:protocol[k] for k in ('implementation_commit', 'upstream_files', 'author_retrieve_k',
                                                'author_refresh_index')}, transport=scores['transport'],
               answer_count=scores['verified_answers'], source_sha256=protocol['source_sha256'],
               code_sha256=protocol.get('frozen_files', {})))
    rows = []
    for case in scores['cases']:
        item = read_json(run / (case['qid'] + '.json'))
        fields = dict(index=item['question_index'], qid=case['qid'], category=case['category'], evidence=case['evidence'])
        for arm in ARMS:
            response, score = item[arm], case[arm]
            if response['answer'] != score['answer']:
                raise ValueError('Recorded answer differs from originally scored answer')
            fields[arm] = dict(score, answer_receipt=response['answer_key'],
                               context_sha256=sha256(response['context'].encode('utf-8')).hexdigest(),
                               actual_citations=response.get('actual_citations'))
        fields['author']['query_receipt'] = item['author']['query_key']
        rows.append(fields)
    write_json(out / 'questions.json', rows)
    print(namespace, len(rows), 'paired questions', flush=True)


def export_experiments():
    folder = BUNDLE / 'experiments'
    folder.mkdir(parents=True, exist_ok=True)
    for name, path in EXPERIMENTS.items():
        source = RUNS / path
        write_json(folder / (name + '.json'), dict(original_sha256=digest(source), result=view(read_json(source))))
    run = RUNS / 'usage_final'
    paired = run / 'paired'
    cases = read_json(paired / 'questions.json')
    write_json(folder / 'chinese-usage.json', dict(
        protocol=read_json(paired / 'protocol.json'), build=read_json(run / 'build.json'),
        summary=read_json(paired / 'summary.json'),
        original_questions_sha256=digest(paired / 'questions.json'),
        cases=[{k: v for k, v in case.items() if k != 'context'} for case in cases]))


def write_manifest():
    sources = [*BUNDLE.rglob('*.json'), *BUNDLE.glob('*.txt'), *PROTOCOLS.glob('*.json')]
    files = {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(sources) if p != BUNDLE / 'manifest.json'}
    write_json(BUNDLE / 'manifest.json', dict(schema_version=1, primary_questions=120,
                                            primary_model_answers=360, files=files))


if __name__ == '__main__':
    source = read_json(SOURCE)
    summary = read_json(PROTOCOLS / 'three_dialogues.json')
    for name, path in DIALOGUES:
        export_dialogue(RUNS / name, path, source, summary)
    export_experiments()
    write_manifest()
