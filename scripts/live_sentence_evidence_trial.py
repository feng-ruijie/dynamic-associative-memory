"""Test whether question-relevant excerpts reduce reading cost on the same evidence sources."""
import argparse
import json
from pathlib import Path
import re
from statistics import mean

import numpy as np

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import render_turn
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_automatic_links_trial import get_reader
from scripts.live_budget_sweep_audit import answer_flags, answer_mentions
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_version_holdout_trial import ANSWER_TOKENS, BATCH, CAPS, PROMPT, VIEWS, count_input, reader_message
from scripts.memconflict_pool_audit import tokens, user_notes
from scripts.memconflict_revision_trial import DATA_SHA


SENTENCE_BOUNDARY = re.compile(r'(?<=[.!?。！？])\s+|\n+')


def sentences(message):
    return [part.strip() for part in SENTENCE_BOUNDARY.split(message) if part.strip()]


def load_notes(data, personas):
    with data.open(encoding='utf-8') as source:
        return {i:{note['id']:dict(turn_id=note['id'],seq=k,topic='',content=note['text'])
                   for k,note in enumerate(user_notes(json.loads(line)),1)}
                for i,line in enumerate(source) if i in personas}


def select_excerpts(records, query, encoder):
    excerpts = []
    for original in records:
        parts = sentences(original['content'])
        if len(parts)>1:
            vectors = encoder.encode_many(parts)
            best = int(np.argmax(vectors @ query))
            excerpts.append(dict(original,content=parts[best]))
        else:
            excerpts.append(original)
    return '\n'.join(render_turn(row) for row in excerpts)


def experiment(args):
    old = read_json(args.reference)
    protocol = old['protocol']
    if (file_hash(args.data)!=DATA_SHA or protocol['data_sha256']!=DATA_SHA
            or protocol['model_revision']!=MODEL_REVISION or protocol['model_weights']!=list(SHARD_HASHES)
            or protocol['answer_tokens']!=ANSWER_TOKENS or protocol['batch_size']!=BATCH
            or protocol['prompt']!=PROMPT or protocol['caps']!=list(CAPS)):
        raise ValueError('The original sources, budgets, and reader must match')
    expected = {(i,q['kind'],cap,view) for i,e in enumerate(protocol['episodes'])
                for q in e['questions'] for cap in CAPS for view in VIEWS}
    frozen = old['rows']
    if len(frozen)!=len(expected) or {(r['episode'],r['kind'],r['cap'],r['view']) for r in frozen}!=expected:
        raise ValueError('The reference is missing a registered comparison')
    plan = dict(code_sha256=file_hash(Path(__file__)),data_sha256=DATA_SHA,
                reference_sha256=file_hash(args.reference),encoder_sha256=EMBED_SHA,
                encoder_code_sha256=file_hash(args.encoder),reader_revision=MODEL_REVISION,
                reader_weights=list(SHARD_HASHES),reader_prompt=PROMPT,caps=list(CAPS),
                batch_size=BATCH,answer_tokens=ANSWER_TOKENS,
                scope='Exploratory same-cohort comparison. Each frozen source is rendered in its original order. '
                      'For multi-sentence messages, keep only the sentence most similar to the question. '
                      'Original answers are reused only if the entire request is unchanged.')
    args.output.mkdir(parents=True,exist_ok=True)
    registered = args.output/'protocol.json'
    if registered.is_file() and read_json(registered)!=plan:
        raise ValueError('The registered comparison has changed')
    write_json(registered,plan)
    notes = load_notes(args.data,set(protocol['personas']))
    encoder = get_encoder(args.encoder)
    original_parts = dict.fromkeys(part for row in frozen for source in row['sources']
                                   for part in sentences(notes[row['persona']][source]['content']))
    if original_parts:
        encoder.encode_many(original_parts)
    reader = get_reader(args)
    cases = []
    for row in frozen:
        episode = protocol['episodes'][row['episode']]
        question = next(q['text'] for q in episode['questions'] if q['kind']==row['kind'])
        original = [notes[row['persona']][source] for source in row['sources']]
        whole = '\n'.join(render_turn(r) for r in original)
        if reader_message(whole,episode['boundary'],question)!=row['message']:
            raise ValueError('A frozen source was reconstructed with different text or order')
        excerpt = select_excerpts(original,encoder.encode(question),encoder)
        message = reader_message(excerpt,episode['boundary'],question)
        budget = count_input(reader.tokenizer,message)
        if budget>row['cap'] or count_input(reader.tokenizer,row['message'])!=row['input_tokens']:
            raise ValueError('Reader input exceeds its cap or differs from the source token audit')
        cases.append(dict(row,message=message,whole_input_tokens=row['input_tokens'],input_tokens=budget,
                          whole_answer=row['answer'],whole_correct=row['correct'],
                          whole_value=answer_mentions(tokens(whole),row['expected']),
                          excerpt_value=answer_mentions(tokens(excerpt),row['expected'])))
    cache = {row['message']:row['answer'] for row in frozen}
    fresh = list(dict.fromkeys(row['message'] for row in cases if row['message'] not in cache))
    cache.update(zip(fresh,reader.generate_many(PROMPT,fresh,ANSWER_TOKENS,BATCH),strict=True))
    for row in cases:
        reply = cache[row['message']]
        del row['message']
        row.update(answer=reply,**answer_flags(reply,row['expected'],row['alternatives']))
    groups = []
    for cap in CAPS:
        for view in VIEWS:
            for kind in ('all','current','previous'):
                group = [r for r in cases if r['cap']==cap and r['view']==view and (kind=='all' or kind==r['kind'])]
                groups.append(dict(cap=cap,view=view,kind=kind,n=len(group),
                                   whole_correct=sum(r['whole_correct'] for r in group),
                                   correct=sum(r['correct'] for r in group),
                                   whole_value=sum(r['whole_value'] for r in group),
                                   excerpt_value=sum(r['excerpt_value'] for r in group),
                                   whole_input=mean(r['whole_input_tokens'] for r in group),
                                   input=mean(r['input_tokens'] for r in group),
                                   wins=sum(r['correct'] and not r['whole_correct'] for r in group),
                                   losses=sum(r['whole_correct'] and not r['correct'] for r in group)))
    write_json(args.output/'results.json',dict(protocol=plan,rows=cases,summary=groups,new_prompts=len(fresh)))
    print(groups,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    experiment(parser.parse_args())
