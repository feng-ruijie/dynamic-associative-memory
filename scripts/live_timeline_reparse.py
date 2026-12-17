"""Recover unambiguous structured replies without changing the model output."""
import argparse
import json
from pathlib import Path

from associative_memory.cli import read_json, write_json
from associative_memory.fact_extraction import JSON_FENCE, decode_fact_list
from scripts.live_budget_sweep_audit import answer_flags, answer_mentions
from scripts.live_memory_trial import file_hash
from scripts.live_timeline_selection_trial import choose, summarize
from scripts.memconflict_pool_audit import tokens
from scripts.natural_update_trial import word_metrics


def recover(reply):
    direct = choose(reply)
    if direct is not None:
        return direct
    values = decode_fact_list(reply)
    if isinstance(values, list) and len(values) == 1 and isinstance(values[0], list):
        return choose(json.dumps({'facts': values[0]}))

    text = reply.strip()
    fenced = JSON_FENCE.fullmatch(text)
    try:
        record = json.loads(fenced[1] if fenced else text)
    except ValueError:
        return None
    if isinstance(record, dict) and set(record) == {'0'} and isinstance(record['0'], str):
        return choose(json.dumps({'facts': [0, record['0']]}))
    return None


def rescore(row):
    result = recover(row['raw_answer'])
    if result is None or row['valid_format']:
        return row
    selection, values = result
    answer = values[selection]
    recovered = dict(row, answer=answer, picked=selection, values=values, valid_format=True)
    if row.get('dataset') == 'native':
        f1, exact = word_metrics(answer, row['expected'])
        recovered.update(f1=f1, correct=exact)
    else:
        recovered.update(answer_flags(answer, row['expected'], row['alternatives']))
        recovered['correct_value_listed'] = any(answer_mentions(tokens(value), row['expected']) for value in values)
    return recovered


def compare(source, output):
    original = read_json(source)
    rows = [rescore(row) for row in original['rows']]
    oracle = [rescore(row) for row in original['oracle']]
    summary, oracle_summary = summarize(rows, oracle)
    decoder = dict(source_sha256=file_hash(source), code_sha256=file_hash(Path(__file__)),
                   policy='Accept one complete nested facts row or one string keyed by 0. '
                          'Reject ambiguous selections and incomplete strings.')
    write_json(output, dict(original, decoder=decoder, summary=summary, oracle_summary=oracle_summary,
                            original_summary=original['summary'], original_oracle_summary=original['oracle_summary'],
                            rows=rows, oracle=oracle))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compare(args.source, args.output)
