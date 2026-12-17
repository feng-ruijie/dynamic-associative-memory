"""Revalidate existing LoCoMo writer replies without rerunning the model."""
import argparse
from collections import Counter
from pathlib import Path

from associative_memory.cli import read_json, write_json
from associative_memory.official_pilot import SOURCE
from scripts.live_locomo_fact_write import DATA_SHA, DIALOGUES, PROMPT, WINDOW, assemble_windows, parse_window, turns_for
from scripts.live_memory_trial import file_hash


def reparse(args):
    saved = read_json(args.original)
    protocol = saved['protocol']
    if (file_hash(SOURCE)!=DATA_SHA or protocol['data_sha256']!=DATA_SHA
            or protocol['dialogues']!=list(DIALOGUES) or protocol['window']!=WINDOW or protocol['prompt']!=PROMPT):
        raise ValueError('The saved replies used a different source or writer')
    samples = {r['sample_id']:r for r in read_json(SOURCE)}
    blocks = [(name,turns) for name in DIALOGUES for turns in assemble_windows(turns_for(samples[name]))]
    rows,receipts = [],[]
    for (name,turns),receipt in zip(blocks,saved['receipts'],strict=True):
        if receipt['dialogue']!=name or receipt['turn_ids']!=[r['turn_id'] for r in turns]:
            raise ValueError('A saved reply is attached to a different source block')
        status,grounded = parse_window(receipt['answer'],turns)
        receipts.append(dict(receipt,status=status))
        rows.extend(dict(row,dialogue=name) for row in grounded)
    summary = dict(saved['summary'],original_statuses=saved['summary']['statuses'],
                   original_facts=saved['summary']['facts'],new_requests=0,
                   statuses=dict(Counter(r['status'] for r in receipts)),source_turns=len(rows),
                   facts=sum(len(r['facts']) for r in rows))
    validation = dict(code_sha256=file_hash(Path(__file__)),
                      parser_sha256=file_hash(Path('associative_memory/fact_extraction.py')),
                      original_facts_sha256=file_hash(args.original))
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/'facts.json',dict(protocol=protocol,validation=validation,summary=summary,
                                            rows=rows,receipts=receipts))
    print('LOCOMO_REPARSED',summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    reparse(parser.parse_args())
