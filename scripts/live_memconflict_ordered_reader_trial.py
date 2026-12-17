"""Test plain chronological answers using the exact evidence from the prior reader comparison."""
import argparse
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json, write_json
from scripts.live_automatic_links_trial import get_reader, writer_input_size
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_previous_direct_trial import CAP
from scripts.live_timeline_selection_trial import captured_inputs, reject_over_cap
from scripts.live_version_holdout_trial import ANSWER_TOKENS, BATCH
from scripts.natural_update_trial import word_metrics


def ordered_instruction(control):
    change = 'If asked how a fact changed, give the previous and new values when both are supported. '
    unused = 'A possible revision label is a pointer to check against the quoted statements. '
    if change not in control or unused not in control:
        raise ValueError('The saved native reader instruction changed')
    return control.replace(change, 'For the latest change, answer in order: earlier value, then later value. '
                           'Include only the period the question asks for. ').replace(unused, '')


def run(args):
    previous = read_json(args.source)
    settings = previous['protocol']['source_pins']
    if (settings['model_revision'] != MODEL_REVISION or settings['model_weights'] != list(SHARD_HASHES)
            or settings['batch_size'] != BATCH or settings['answer_tokens'] != ANSWER_TOKENS):
        raise ValueError('The controls were generated with a different reader setup')
    baseline_prompt = previous['protocol']['control_prompts']['native']
    prompt = ordered_instruction(baseline_prompt)
    rows = [dict(r, backward_answer=r['answer'], backward_f1=r['f1'], backward_input=r['input_tokens'])
            for r in previous['rows'] if r['dataset'] == 'native' and r['cap'] == CAP]
    if len(rows) != 56:
        raise ValueError('Expected all native questions from the tuning cohort')
    messages = captured_inputs(args.receipts, {r['request_sha256'] for r in rows})
    plan = dict(code_sha256=file_hash(Path(__file__)), source_sha256=file_hash(args.source), prompt=prompt,
                source_pins=settings, cap=CAP, model_revision=MODEL_REVISION,
                requests=[r['request_sha256'] for r in rows], batch_size=BATCH, answer_tokens=ANSWER_TOKENS,
                scope='Exploratory after reading the earlier comparison. Reuse the identical evidence and request '
                      'plain answers with the earlier value first when the question asks about the latest change.')
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / 'protocol.json'
    if protocol.exists() and read_json(protocol) != plan:
        raise ValueError('The order experiment changed')
    write_json(protocol, plan)
    reader = get_reader(args)
    ordered = [messages[r['request_sha256']] for r in rows]
    for row, message in zip(rows, ordered, strict=True):
        if writer_input_size(reader.tokenizer, baseline_prompt, message) != row['old_input']:
            raise ValueError('The control prompt no longer matches its recorded token count')
        row['input_tokens'] = writer_input_size(reader.tokenizer, prompt, message)
        reject_over_cap(row['input_tokens'], CAP, 'Chronological reader')
    answers = reader.generate_many(prompt, ordered, ANSWER_TOKENS, BATCH)
    for row, answer in zip(rows, answers, strict=True):
        row['f1'], row['correct'] = word_metrics(answer, row['expected'])
        row.update(answer=answer, output_tokens=len(reader.tokenizer(answer, add_special_tokens=False).input_ids))
    summary = [dict(kind=kind, n=len(group), old_f1=100 * mean(r['old_f1'] for r in group),
                    backward_f1=100 * mean(r['backward_f1'] for r in group), ordered_f1=100 * mean(r['f1'] for r in group),
                    mean_input=mean(r['input_tokens'] for r in group))
               for kind in ('all', 'dynamic_conflict', 'static_conflict', 'conditional_conflict')
               for group in [[r for r in rows if kind == 'all' or r['kind'] == kind]]]
    write_json(args.output / 'results.json', dict(protocol=plan, rows=rows, summary=summary))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--receipts', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
