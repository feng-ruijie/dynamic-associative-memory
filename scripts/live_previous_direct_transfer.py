"""Check backward value selection on earlier boundaries and native MemConflict questions."""
import argparse
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json, write_json
from scripts.live_automatic_links_trial import get_reader, writer_input_size
from scripts.live_budget_sweep_audit import answer_flags
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_previous_direct_trial import CAP, PROMPT
from scripts.live_timeline_selection_trial import captured_inputs, reject_over_cap
from scripts.live_version_holdout_trial import ANSWER_TOKENS, BATCH
from scripts.natural_update_trial import word_metrics


def native_instruction(control):
    change = 'If asked how a fact changed, give the previous and new values when both are supported. '
    unused = 'A possible revision label is a pointer to check against the quoted statements. '
    if change not in control or unused not in control:
        raise ValueError('The saved native reader instruction changed')
    return control.replace(change, 'For changes, find the latest value and walk backward to the first '
                           'different confirmed value. Give both if asked. ').replace(unused, '')


def paired_stats(rows, dataset, kind):
    group = [r for r in rows if r['dataset'] == dataset and (kind == 'all' or r['kind'] == kind)]
    result = dict(dataset=dataset, kind=kind, n=len(group),
                  old_correct=sum(r['old_correct'] for r in group), correct=sum(r['correct'] for r in group),
                  fixed=sum(r['correct'] and not r['old_correct'] for r in group),
                  regressed=sum(r['old_correct'] and not r['correct'] for r in group),
                  mean_old_input=mean(r['old_input'] for r in group), mean_input=mean(r['input_tokens'] for r in group))
    if dataset == 'native':
        result.update(old_f1=100 * mean(r['old_f1'] for r in group), f1=100 * mean(r['f1'] for r in group))
    return result


def run(args):
    saved = read_json(args.source)
    control = saved['protocol']
    if (control['model_revision'] != MODEL_REVISION or control['model_weights'] != list(SHARD_HASHES)
            or control['batch_size'] != BATCH or control['answer_tokens'] != ANSWER_TOKENS):
        raise ValueError('The controls were generated with a different reader setup')
    baselines = {'earlier': control['read_prompts']['synthetic'], 'native': control['read_prompts']['native']}
    prompts = {'earlier': PROMPT, 'native': native_instruction(baselines['native'])}
    rows = [dict(r, old_answer=r['answer'], old_correct=r['correct'], old_input=r['input_tokens'], old_f1=r.get('f1'))
            for r in saved['rows'] if r['dataset'] in prompts and r['cap'] == CAP and r['policy'] == 'atom_full']
    if {k: sum(r['dataset'] == k for r in rows) for k in prompts} != {'earlier': 42, 'native': 56}:
        raise ValueError('The saved controls do not cover the earlier and native test cases')
    inputs = captured_inputs(args.receipts, {r['request_sha256'] for r in rows})
    plan = dict(source_sha256=file_hash(args.source), code_sha256=file_hash(Path(__file__)),
                prompt_source_sha256=file_hash(Path('scripts/live_previous_direct_trial.py')),
                prompts=prompts, control_prompts=baselines, source_pins=control, cap=CAP,
                requests=[r['request_sha256'] for r in rows],
                scope='Frozen retrieved evidence from earlier boundaries on the same trajectories, and native '
                      'questions. The native prompt retains its support for questions that request both values.')
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / 'protocol.json'
    if protocol_file.exists() and read_json(protocol_file) != plan:
        raise ValueError('The transfer experiment changed')
    write_json(protocol_file, plan)
    reader = get_reader(args)
    for dataset, prompt in prompts.items():
        group = [r for r in rows if r['dataset'] == dataset]
        messages = [inputs[r['request_sha256']] for r in group]
        for row, message in zip(group, messages, strict=True):
            if writer_input_size(reader.tokenizer, baselines[dataset], message) != row['old_input']:
                raise ValueError('The control token count changed')
            row['input_tokens'] = writer_input_size(reader.tokenizer, prompt, message)
            reject_over_cap(row['input_tokens'], CAP, 'Transfer reader')
        answers = reader.generate_many(prompt, messages, ANSWER_TOKENS, BATCH)
        for row, answer in zip(group, answers, strict=True):
            row.update(answer=answer, output_tokens=len(reader.tokenizer(answer, add_special_tokens=False).input_ids))
            if dataset == 'native':
                row['f1'], row['correct'] = word_metrics(answer, row['expected'])
            else:
                row.update(answer_flags(answer, row['expected'], row['alternatives']))
    kinds = {'earlier': ('all', 'as_of', 'original'), 'native': ('all', 'dynamic_conflict', 'static_conflict', 'conditional_conflict')}
    summary = [paired_stats(rows, dataset, kind) for dataset, subgroups in kinds.items() for kind in subgroups]
    write_json(args.output / 'results.json', dict(protocol=plan, summary=summary, rows=rows))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--receipts', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
