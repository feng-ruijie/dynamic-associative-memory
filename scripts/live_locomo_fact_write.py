"""Extract source-grounded facts in causal blocks on LoCoMo dialogues."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path

from associative_memory.cli import read_json, write_json
from associative_memory.evidence import clean_source
from associative_memory.fact_extraction import decode_fact_list, normalize_attribute, parse_facts
from associative_memory.official_pilot import SOURCE
from associative_memory.official_replication import raw_history
from scripts.live_automatic_links_trial import get_reader, writer_input_size
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_version_holdout_trial import TEMPLATE_SHA, TOKENIZER_SHA


DATA_SHA = '79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4'
DIALOGUES = ('conv-41','conv-43','conv-44','conv-47','conv-48')
WINDOW = 8
BATCH = 8
OUTPUT_TOKENS = 240
PROMPT = (
    'Extract useful factual details from the conversation block. Its items are [speaker, utterance], in order. '
    'Keep stated personal details, events, dates, plans, preferences, and changes. Ignore greetings, '
    'questions without a factual assertion, and speculation. Keep at most one or two facts per item. '
    'For each fact output [item number starting at 1, short stable entity and attribute name, exact value '
    'copied from that one utterance]. The attribute names the entity and property without their value. '
    'Do not copy facts across source items. Example: the third item says "My exam is on Tuesday" and '
    'its speaker is Lina: {"facts":[[3,"Lina exam date","Tuesday"]]}. '
    'Return only a JSON object with key facts and an array of rows. Return {"facts":[]} if none.'
)


def turns_for(sample):
    return [dict(turn_id=row['interaction_id'],seq=i,speaker=row['speaker_id'],
                 date=row['recorded_at'],session=row['session_id'],content=clean_source(row),
                 topic=row['speaker_id']+' | '+row['recorded_at'])
            for i,row in enumerate(raw_history(sample)['namespaces'][0]['raw_interactions'],1)]


def assemble_windows(turns):
    for _,session in groupby(turns,key=lambda row:row['session']):
        items = list(session)
        for start in range(0,len(items),WINDOW):
            yield items[start:start+WINDOW]


def parse_window(reply, turns):
    decoded = decode_fact_list(reply)
    if decoded is None:
        return 'invalid_format',[]
    grouped = defaultdict(list)
    for item in decoded:
        if not isinstance(item,list) or len(item)!=3:
            continue
        position,label,value = item
        if isinstance(position,str) and position.isascii() and position.isdecimal():
            position = int(position)
        if type(position) is int and 1<=position<=len(turns):
            grouped[position].append([label,value])
    rows = []
    for position,raw in sorted(grouped.items()):
        turn = turns[position-1]
        _,facts = parse_facts(json.dumps(dict(facts=raw),ensure_ascii=False),turn['content'])
        for fact in facts:
            attribute = turn['speaker']+' | '+fact['attribute']
            fact.update(attribute=attribute,key=normalize_attribute(attribute),available_at=turns[-1]['seq'])
        if facts:
            rows.append(dict(id=turn['turn_id'],seq=turn['seq'],facts=facts))
    return ('grounded' if rows else 'rejected' if decoded else 'empty'),rows


def experiment(args):
    if file_hash(SOURCE)!=DATA_SHA:
        raise ValueError('The pinned LoCoMo release differs')
    samples = {sample['sample_id']:sample for sample in read_json(SOURCE)}
    plan = dict(code_sha256=file_hash(Path(__file__)),
                parser_sha256=file_hash(Path('associative_memory/fact_extraction.py')),
                data_sha256=DATA_SHA,dialogues=list(DIALOGUES),window=WINDOW,prompt=PROMPT,
                writer_revision=MODEL_REVISION,writer_weights=list(SHARD_HASHES),precision='BF16',
                tokenizer_sha256=TOKENIZER_SHA,chat_template_sha256=TEMPLATE_SHA,
                batch_size=BATCH,output_tokens=OUTPUT_TOKENS,
                scope='All turns of five additional LoCoMo dialogues. Batches stay within sessions. An '
                      'excerpt is attributed to its own speaker and delayed to the end of the batch.')
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output/'write_protocol.json'
    if path.is_file() and read_json(path)!=plan:
        raise ValueError('The registered LoCoMo writer changed')
    write_json(path,plan)
    blocks = []
    for dialogue in DIALOGUES:
        blocks.extend((dialogue,turns) for turns in assemble_windows(turns_for(samples[dialogue])))
    messages = [json.dumps([[row['speaker'],row['content']] for row in turns],ensure_ascii=False)
                for _,turns in blocks]
    print('LOCOMO_WRITE_REGISTERED',len(blocks),'windows',sum(len(turns) for _,turns in blocks),'turns',flush=True)
    reader = get_reader(args)
    replies = reader.generate_many(PROMPT,messages,OUTPUT_TOKENS,BATCH)
    rows, receipts = [], []
    for (dialogue,turns),reply in zip(blocks,replies,strict=True):
        status,facts = parse_window(reply,turns)
        receipts.append(dict(dialogue=dialogue,turn_ids=[r['turn_id'] for r in turns],status=status,answer=reply))
        rows.extend(dict(r,dialogue=dialogue) for r in facts)
    summary = dict(windows=len(blocks),turns=sum(len(turns) for _,turns in blocks),
                   requests=len(set(messages)),input_tokens=sum(writer_input_size(reader.tokenizer,PROMPT,text)
                                                                for text in dict.fromkeys(messages)),
                   visible_output_tokens=sum(len(reader.tokenizer(reply,add_special_tokens=False).input_ids)
                                             for reply in replies),
                   statuses=dict(Counter(r['status'] for r in receipts)),source_turns=len(rows),
                   facts=sum(len(r['facts']) for r in rows))
    write_json(args.output/'facts.json',dict(protocol=plan,summary=summary,rows=rows,receipts=receipts))
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    experiment(parser.parse_args())
