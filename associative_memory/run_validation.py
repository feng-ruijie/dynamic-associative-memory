"""Pure checks for complete, reproducible result sets before reporting scores."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def load_completed_run(run_dir, labels_path):
    run_dir, labels_path = Path(run_dir), Path(labels_path)
    manifest_path = run_dir / 'manifest.json'
    if not manifest_path.is_file():
        raise ValueError('Run has no completion manifest; results may still be partial')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    expected_hash = manifest.get('labels_sha256', manifest.get('labels_hash'))
    if expected_hash != sha256(labels_path.read_bytes()).hexdigest():
        raise ValueError('Evaluation labels differ from the completed run manifest')
    labels = json.loads(labels_path.read_text(encoding='utf-8'))['namespaces']
    expected = {(ns, q['query_id']) for ns, qs in labels.items() for q in qs}
    if not expected or len(expected) != sum(len(qs) for qs in labels.values()):
        raise ValueError('Empty or duplicate evaluation question IDs')
    rows = [json.loads(line) for line in (run_dir/'results.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    expected_modes = {'amem_original_core'} if 'upstream_commit' in manifest else {'raw','vector','static','dynamic'}
    if manifest.get('evaluation_kind')=='raw_budget_fill_control':
        expected_modes={'raw_budget_fill'}
    if manifest.get('evaluation_kind')=='budget_fill_control':
        controlled=manifest.get('controlled_mode')
        if controlled not in ('raw','vector'):raise ValueError('Unknown budget-fill control')
        expected_modes={controlled+'_budget_fill'}
    observed_modes = {r.get('mode','amem_original_core') for r in rows}
    if manifest.get('evaluation_kind') == 'memory_reader_paired':
        expected_modes = {'before', 'reader_only', 'memory_only', 'after'}
    if observed_modes != expected_modes:
        raise ValueError('Missing or unexpected method results')
    question_lookup = {(ns,q['query_id']):q for ns,qs in labels.items() for q in qs}
    for mode in expected_modes:
        subset=[r for r in rows if r.get('mode','amem_original_core')==mode]
        counts=Counter((r['namespace_id'],r['query_id']) for r in subset)
        if set(counts)!=expected or any(count!=1 for count in counts.values()):
            raise ValueError(f'{mode}: missing, duplicated or unexpected questions')
        for row in subset:
            gold=question_lookup[(row['namespace_id'],row['query_id'])]
            if row.get('question')!=gold['query']:
                raise ValueError('Question text changed since evaluation')
            if not isinstance(row.get('answer',{}).get('answer'),str):
                raise ValueError('Missing generated answer')
            token_count=row.get('context_tokens',row.get('retrieval',{}).get('context_tokens'))
            limit=manifest.get('budget_tokens',manifest.get('config',{}).get('budget_tokens'))
            if type(token_count) is not int or not isinstance(limit,int) or not 0<=token_count<=limit:
                raise ValueError('Context token accounting is missing or exceeds budget')
    return manifest, labels, rows


def verify_unused_build(store, system):
    """A construction snapshot must not contain previous training/test runs."""
    if store.conn.execute('SELECT COUNT(*) FROM runs').fetchone()[0]:
        raise ValueError('Reuse requires a pre-run construction snapshot; learned/test databases are not accepted')
    from .store import Store
    with Store(':memory:') as expected:
        for scenario in system['namespaces']:
            for raw in scenario['raw_interactions']:
                expected.add_raw(raw)
        actual_ns={row[0] for row in store.conn.execute('SELECT DISTINCT namespace_id FROM raw_interactions')}
        wanted_ns={s['namespace_id'] for s in system['namespaces']}
        if actual_ns!=wanted_ns:
            raise ValueError('Reused snapshot contains different namespaces')
        for ns in wanted_ns:
            if store.list_raw(ns)!=expected.list_raw(ns):
                raise ValueError('Reused snapshot contains different original records')
