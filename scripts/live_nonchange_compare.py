"""Assemble the fixed non-update comparison and make a masked reference-review packet."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json, write_json
from scripts.live_memconflict_change_review import prepare
from scripts.live_memory_trial import file_hash
from scripts.live_nonchange_baseline import COHORT_SHA
from scripts.live_version_holdout_trial import reader_message


CONTROL_ARMS = (('history', 'standard'), ('predecessor', 'backward'))
READER_FIELDS = ('model_revision', 'tokenizer_sha256', 'template_sha256', 'answer_tokens', 'batch_size', 'caps')


def key(row):
    return row['persona'], row['session'], row['id']


def compare(control, trials, output):
    original = read_json(control)
    registration = control.with_name('protocol.json')
    fixed = read_json(registration)
    if file_hash(registration) != COHORT_SHA or original['protocol'] != fixed:
        raise ValueError('The control results differ from their registered protocol')
    cases = {key(r): r for r in fixed['cases'] if r['kind'] != 'dynamic_conflict'}
    if len(cases) != 32:
        raise ValueError('Expected the frozen group of 32 questions')
    scope = {(k, cap) for k in cases for cap in fixed['caps']}
    rows = [r for r in original['rows'] if key(r) in cases and (r['retrieval'], r['reader']) in CONTROL_ARMS]
    expected_control = {(k, cap, *arm) for k, cap in scope for arm in CONTROL_ARMS}
    if len(rows) != len(expected_control) or {(key(r), r['cap'], r['retrieval'], r['reader']) for r in rows} != expected_control:
        raise ValueError('A control arm has a missing or duplicate answer')

    reader_pins = {field: fixed[field] for field in READER_FIELDS}
    reader_pins.update(cohort_sha256=COHORT_SHA, data_sha256=fixed['data_sha256'], weights=fixed['model_weights'],
                       prompt=fixed['prompts']['standard'])
    pins = {}
    for path in trials:
        run = read_json(path)
        cfg = run['protocol']
        trial_registration = path.with_name('protocol.json')
        if read_json(trial_registration) != cfg:
            raise ValueError(f'{path} differs from its registered protocol')
        for field, expected in reader_pins.items():
            if cfg.get(field) != expected:
                raise ValueError(f'{path} differs in {field}')
        if len(run['rows']) != len(scope) or {(key(r), r['cap']) for r in run['rows']} != scope:
            raise ValueError(f'{path} is missing a question or budget')
        if len({r['retrieval'] for r in run['rows']}) != 1 or any(r['reader'] != 'standard' for r in run['rows']):
            raise ValueError(f'{path} mixes retrieval methods or answering prompts')
        for r in run['rows']:
            message = reader_message('\n'.join(r['evidence']), r['boundary'], r['question'])
            if sha256(message.encode()).hexdigest() != r['request_sha256']:
                raise ValueError(f'{path} has evidence that differs from its answer request')
        pins[str(path)] = {'sha256': file_hash(path), 'registration_sha256': file_hash(trial_registration), 'protocol': cfg,
                           'construction_cost': run.get('creation_cost', run.get('writer_cost'))}
        rows.extend(run['rows'])

    for r in rows:
        c = cases[key(r)]
        if any(r[k] != c[k] for k in ('question', 'reference', 'kind', 'boundary')) or r['input_tokens'] > r['cap']:
            raise ValueError('A comparison row changed the question, reference, time boundary or budget')
        answer_input = r['input_tokens']
        rewrite_input = r.get('rewrite_input', 0)
        if (type(answer_input) is not int or answer_input <= 0 or type(rewrite_input) is not int or rewrite_input < 0
                or r.get('total_query_input', answer_input) != answer_input + rewrite_input):
            raise ValueError('Inconsistent answer or rewrite input accounting')
    names = Counter((r['retrieval'], r['reader'], r['cap']) for r in rows)
    if any(n != 32 for n in names.values()):
        raise ValueError('An arm has duplicate or missing answers')
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    for method, reader, cap in sorted(names):
        group = [r for r in rows if (r['retrieval'], r['reader'], r['cap']) == (method, reader, cap)]
        summary.append(dict(method=method, reader=reader, cap=cap, n=len(group),
                            mean_answer_input=mean(r['input_tokens'] for r in group),
                            mean_rewrite_input=mean(r.get('rewrite_input', 0) for r in group),
                            mean_query_input=mean(r.get('total_query_input', r['input_tokens']) for r in group),
                            queries_above_cap=sum(r.get('total_query_input', r['input_tokens']) > cap for r in group),
                            mean_answer_output=mean(r['output_tokens'] for r in group),
                            unknown=sum(r['answer'].strip().strip('.').casefold() == 'unknown' for r in group)))
    combined = output / 'results.json'
    write_json(combined, dict(protocol=dict(control_sha256=file_hash(control), cohort_sha256=COHORT_SHA, comparisons=pins),
                             summary=summary, rows=rows))
    prepare(combined, output / 'review', None, 'other')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--trial', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compare(args.control, args.trial, args.output)
