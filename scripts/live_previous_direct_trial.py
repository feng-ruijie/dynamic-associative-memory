"""Test a plain answer after explicitly tracking distinct successive values."""
import argparse
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json, write_json
from scripts.live_automatic_links_trial import get_reader, writer_input_size
from scripts.live_budget_sweep_audit import answer_flags, answer_mentions
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_timeline_selection_trial import captured_inputs, digest, oracle_cases, reject_over_cap
from scripts.live_version_holdout_trial import ANSWER_TOKENS, BATCH, PROMPT as DIRECT
from scripts.memconflict_pool_audit import tokens


PROMPT = (
    'Use only confirmed user statements about the asked attribute. Higher turns are later. '
    'For the current value, use the latest applicable statement. For the immediately previous '
    'value, walk backward from the latest value. Skip any repetitions of it and use the first '
    'different confirmed value. Give only the value, or Unknown if unsupported.'
)
CAP = 1400


def run(args):
    old = read_json(args.source)
    reference = read_json(args.reference)
    frozen = old['protocol']
    if (frozen['reference_sha256'] != file_hash(args.reference) or frozen['model_revision'] != MODEL_REVISION
            or frozen['model_weights'] != list(SHARD_HASHES) or frozen['read_prompts']['synthetic'] != DIRECT):
        raise ValueError('The control does not use the same data, prompts and model')
    fixed = [r for r in old['rows'] if (r['dataset'], r['policy'], r['cap']) == ('latest', 'atom_full', CAP)]
    if len(fixed) != 42:
        raise ValueError('Expected both question types for all 21 trajectories')
    inputs = captured_inputs(args.receipts, {r['request_sha256'] for r in fixed})
    rows = [dict(r, message=inputs[r['request_sha256']], cohort='retrieved', old_input=r['input_tokens'],
                 old_answer=r['answer'], old_correct=r['correct']) for r in fixed]
    oracle = oracle_cases(args, reference)
    for row in oracle:
        row.update(cohort='oracle', cap=CAP)

    args.output.mkdir(parents=True, exist_ok=True)
    plan = dict(code_sha256=file_hash(Path(__file__)), source_sha256=file_hash(args.source),
                oracle_implementation_sha256=file_hash(Path('scripts/live_timeline_selection_trial.py')),
                reference_sha256=file_hash(args.reference), data_sha256=file_hash(args.data), prompt=PROMPT,
                control_prompt=DIRECT, model_revision=MODEL_REVISION, weights=list(SHARD_HASHES),
                batch_size=BATCH, answer_tokens=ANSWER_TOKENS, cap=CAP,
                requests=[digest(r['message']) for r in rows + oracle],
                scope='Exploratory follow-up on the already inspected MemConflict trajectories. One plain-answer '
                      'instruction for both kinds of question preserves the same source messages and order.')
    protocol_file = args.output / 'protocol.json'
    if protocol_file.exists() and read_json(protocol_file) != plan:
        raise ValueError('The fixed evidence trial changed')
    write_json(protocol_file, plan)
    reader = get_reader(args)
    for row in rows + oracle:
        message = row['message']
        baseline_input = writer_input_size(reader.tokenizer, DIRECT, message)
        if row.get('old_input', baseline_input) != baseline_input:
            raise ValueError('The control token count changed')
        row['old_input'] = baseline_input
        row['input_tokens'] = writer_input_size(reader.tokenizer, PROMPT, message)
        reject_over_cap(max(baseline_input, row['input_tokens']), CAP, 'Direct reader')
    baseline = reader.generate_many(DIRECT, [r['message'] for r in oracle], ANSWER_TOKENS, BATCH)
    for row, reply in zip(oracle, baseline, strict=True):
        row.update(old_answer=reply, old_correct=answer_flags(reply, row['expected'], row['alternatives'])['correct'])
    replies = reader.generate_many(PROMPT, [r['message'] for r in rows + oracle], ANSWER_TOKENS, BATCH)
    for row, reply in zip(rows + oracle, replies, strict=True):
        message = row.pop('message')
        row.update(answer=reply, request_sha256=digest(message),
                   value_present=answer_mentions(tokens(message.rsplit('\nTurn boundary:', 1)[0]), row['expected']),
                   output_tokens=len(reader.tokenizer(reply, add_special_tokens=False).input_ids),
                   **answer_flags(reply, row['expected'], row['alternatives']))
    summary = []
    for cohort in ('retrieved', 'oracle'):
        for kind in ('previous', 'current'):
            pool = [r for r in rows + oracle if (r['cohort'], r['kind']) == (cohort, kind)]
            summary.append(dict(cohort=cohort, kind=kind, n=len(pool),
                                old_correct=sum(r['old_correct'] for r in pool), correct=sum(r['correct'] for r in pool),
                                present=sum(r['value_present'] for r in pool), unknown=sum(r['unknown'] for r in pool),
                                wrong_version=sum(r['wrong_version'] for r in pool),
                                mean_old_input=mean(r['old_input'] for r in pool), mean_input=mean(r['input_tokens'] for r in pool)))
    write_json(args.output / 'results.json', dict(protocol=plan, summary=summary, rows=rows, oracle=oracle))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--receipts', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
