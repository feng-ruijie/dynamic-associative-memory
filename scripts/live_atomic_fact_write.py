"""Extract independently grounded facts from the frozen automatic gate."""
import argparse
from collections import Counter
import json
from pathlib import Path

from associative_memory.cli import read_json, write_json
from associative_memory.fact_extraction import EXTRACT_PROMPT, MAX_FACTS, parse_facts
from scripts.live_automatic_links_trial import get_reader, writer_input_size
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_version_holdout_trial import TEMPLATE_SHA, TOKENIZER_SHA
from scripts.memconflict_pool_audit import user_notes
from scripts.memconflict_revision_trial import DATA_SHA


BATCH = 8
OUTPUT_TOKENS = 160


def extract(args):
    gate = read_json(args.candidates)
    source = gate['protocol']
    if file_hash(args.data)!=DATA_SHA or source['data_sha256']!=DATA_SHA:
        raise ValueError('The gate and extractor must use the same pinned data')
    by_key = {(row['persona'],row['id']):row for row in gate['candidates']}
    if len(by_key)!=len(gate['candidates']):
        raise ValueError('A write request occurs more than once')
    personas = {int(i):n for i,n in source['limits'].items()}
    rows = []
    with args.data.open(encoding='utf-8') as file:
        for persona,line in enumerate(file):
            if persona not in personas:
                continue
            for seq,note in enumerate(user_notes(json.loads(line)),1):
                if seq>personas[persona]:
                    break
                key = (persona,note['id'])
                if key not in by_key:
                    continue
                request = by_key[key]
                if request['seq']!=seq or json.loads(request['message'])['new_statement']!=note['text']:
                    raise ValueError('The gate input differs from the original message')
                rows.append(dict(persona=persona,id=note['id'],seq=seq,text=note['text']))
    if len(rows)!=len(by_key):
        raise ValueError('A registered write request is missing')
    plan = dict(code_sha256=file_hash(Path(__file__)),
                extractor_sha256=file_hash(Path('associative_memory/fact_extraction.py')),
                data_sha256=DATA_SHA,candidates_sha256=file_hash(args.candidates),
                limits=source['limits'],reference_sha256=source['reference_sha256'],
                writer_revision=MODEL_REVISION,writer_weights=list(SHARD_HASHES),precision='BF16',
                tokenizer_sha256=TOKENIZER_SHA,chat_template_sha256=TEMPLATE_SHA,
                batch_size=BATCH,output_tokens=OUTPUT_TOKENS,max_facts=MAX_FACTS,prompt=EXTRACT_PROMPT,
                scope='All requests from the frozen automatic gate. The writer sees only the new human utterance. '
                      'Each accepted value is an exact span and its original message is preserved.')
    if args.reuse_responses is not None:
        plan['responses_sha256'] = file_hash(args.reuse_responses)
    args.output.mkdir(parents=True,exist_ok=True)
    registered = args.output/'protocol.json'
    if registered.is_file() and read_json(registered)!=plan:
        raise ValueError('The atomic writer registration changed')
    write_json(registered,plan)
    print('ATOMIC_REGISTERED',len(rows),'written requests',flush=True)
    messages = list(dict.fromkeys(row['text'] for row in rows))
    counts = dict(compared=len(rows),requests=len(messages))
    by_source = {}
    by_text = {}
    if args.reuse_responses is not None:
        prior = read_json(args.reuse_responses)
        same = ('data_sha256','candidates_sha256','writer_revision','writer_weights','tokenizer_sha256',
                'chat_template_sha256','batch_size','output_tokens','prompt')
        if any(prior['protocol'][k]!=plan[k] for k in same):
            raise ValueError('The recorded answers used different writer requests or settings')
        by_source = {(row['persona'],row['id'],row['seq']):row['answer'] for row in prior['rows']}
        if (len(by_source)!=len(rows)
                or by_source.keys()!={(row['persona'],row['id'],row['seq']) for row in rows}):
            raise ValueError('The recorded answers omitted or changed a source')
        counts.update(input_tokens=prior['summary']['input_tokens'],
                      visible_output_tokens=prior['summary']['visible_output_tokens'],new_requests=0,
                      original_statuses=prior['summary']['statuses'])
    else:
        reader = get_reader(args)
        replies = reader.generate_many(EXTRACT_PROMPT,messages,OUTPUT_TOKENS,BATCH)
        by_text = dict(zip(messages,replies,strict=True))
        counts.update(input_tokens=sum(writer_input_size(reader.tokenizer,EXTRACT_PROMPT,text) for text in messages),
                      visible_output_tokens=sum(len(reader.tokenizer(reply,add_special_tokens=False).input_ids)
                                                for reply in replies),new_requests=len(messages))
    for row in rows:
        text = row.pop('text')
        raw = by_source[row['persona'],row['id'],row['seq']] if by_source else by_text[text]
        status,facts = parse_facts(raw,text)
        row.update(status=status,facts=facts,answer=raw)
    summary = dict(counts,statuses=dict(Counter(row['status'] for row in rows)),
                   facts=sum(len(row['facts']) for row in rows))
    write_json(args.output/'facts.json',dict(protocol=plan,summary=summary,rows=rows))
    print(summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--candidates',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reuse-responses',type=Path)
    extract(parser.parse_args())
