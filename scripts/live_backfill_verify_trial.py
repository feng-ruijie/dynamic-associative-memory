"""Check recovered facts against an independent extraction from their own source."""
import argparse
import json
from pathlib import Path

from associative_memory.cli import read_json, write_json
from associative_memory.fact_extraction import EXTRACT_PROMPT, parse_facts
from scripts.live_atomic_fact_write import BATCH, OUTPUT_TOKENS
from scripts.live_automatic_links_trial import get_reader, writer_input_size
from scripts.live_memory_trial import file_hash
from scripts.memconflict_pool_audit import tokens,user_notes
from scripts.memconflict_revision_trial import DATA_SHA


def attribute_key(key):
    return key.removeprefix('user s ').removeprefix('user ')


def independently_supported(fact, extracted):
    return any(attribute_key(fact['key'])==attribute_key(other['key'])
               and tokens(fact['value'])==tokens(other['value']) for other in extracted)


def experiment(args):
    original = read_json(args.atomic)
    backfill = read_json(args.backfill)
    old = original['protocol']
    if (file_hash(args.data)!=DATA_SHA or backfill['protocol']['input_facts_sha256']!=file_hash(args.atomic)
            or old['prompt']!=EXTRACT_PROMPT or old['batch_size']!=BATCH or old['output_tokens']!=OUTPUT_TOKENS):
        raise ValueError('The verification needs the original messages, writer, and grounded facts')
    plan = dict(backfill['protocol'],verification_code_sha256=file_hash(Path(__file__)),
                unverified_facts_sha256=file_hash(args.backfill),verification_prompt=EXTRACT_PROMPT,
                verification_scope='Extract facts from an earlier source independently of its later update. '
                                   'Keep a backfilled fact only if the original source independently yields '
                                   'the same attribute and normalized value, keeping its discovery turn.')
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output/'protocol.json'
    if path.is_file() and read_json(path)!=plan:
        raise ValueError('The verification registration has changed')
    write_json(path,plan)
    direct = {(row['persona'],row['id']):row['facts'] for row in original['rows']}
    to_check = {(row['persona'],row['id']) for row in backfill['rows']
                if any('available_at' in f for f in row['facts'])}
    fresh = to_check-direct.keys()
    notes = {}
    with args.data.open(encoding='utf-8') as source:
        for persona,line in enumerate(source):
            if str(persona) not in old['limits']:
                continue
            for row in user_notes(json.loads(line)):
                key = (persona,row['id'])
                if key in fresh:
                    notes[key] = row['text']
    if notes.keys()!=fresh:
        raise ValueError('A recovered fact has no archived original message')
    print('VERIFY_REGISTERED',len(to_check),'sources',len(fresh),'new source extractions',flush=True)
    messages = list(dict.fromkeys(notes.values()))
    by_message = {}
    input_tokens = 0
    if messages:
        reader = get_reader(args)
        replies = reader.generate_many(EXTRACT_PROMPT,messages,OUTPUT_TOKENS,BATCH)
        by_message = {text:dict(answer=reply,facts=parse_facts(reply,text)[1])
                      for text,reply in zip(messages,replies,strict=True)}
        input_tokens = sum(writer_input_size(reader.tokenizer,EXTRACT_PROMPT,text) for text in messages)
    all_verified = {**direct,**{key:by_message[text]['facts'] for key,text in notes.items()}}
    rows = []
    audit = []
    for row in backfill['rows']:
        key = (row['persona'],row['id'])
        accepted = []
        for fact in row['facts']:
            if 'available_at' not in fact:
                accepted.append(fact)
            else:
                keep = independently_supported(fact,all_verified[key])
                audit.append(dict(persona=row['persona'],source=row['id'],fact=fact,kept=keep,
                                  source_facts=all_verified[key]))
                if keep:
                    accepted.append(fact)
        rows.append(dict(row,facts=accepted))
    summary = dict(backfill['summary'],unverified_facts=backfill['summary']['facts'],
                   facts=sum(len(r['facts']) for r in rows),
                   input_tokens=backfill['summary']['input_tokens']+input_tokens,
                   verification_input_tokens=input_tokens,
                   verification_requests=len(messages),checked_backfills=len(audit),
                   kept_backfills=sum(row['kept'] for row in audit),reused_sources=len(to_check)-len(fresh))
    write_json(args.output/'facts.json',dict(protocol=plan,summary=summary,rows=rows,verification=audit))
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--atomic',type=Path,required=True)
    parser.add_argument('--backfill',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    experiment(parser.parse_args())
