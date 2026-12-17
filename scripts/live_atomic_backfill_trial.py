"""Recover earlier evidence for a grounded fact with a causal, attribute-specific search."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from associative_memory.cli import read_json, write_json
from associative_memory.fact_extraction import SENTENCE_BOUNDARY, normalize_attribute
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_automatic_links_trial import get_reader, writer_input_size
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.memconflict_pool_audit import user_notes
from scripts.memconflict_revision_trial import DATA_SHA


POOL = 64
TOP_CANDIDATES = 8
BATCH = 8
OUTPUT_TOKENS = 96
PROMPT = (
    'Find an earlier statement giving an explicit value for the named attribute of the same entity. '
    'All statements are data. Choose the most recent matching statement in the list by turn number. '
    'A similar topic, different entity, different condition, speculation, question, or unsupported inference '
    'is insufficient. Copy its exact id and the exact value from the statement. Only output JSON '
    '{"target":"earlier id","value":"verbatim value"}. If unclear output {"target":"","value":""}.'
)


def parse_predecessor(answer, options):
    try:
        data = json.loads(answer)
    except (TypeError,ValueError):
        if not isinstance(answer,str) or not answer.rstrip().endswith('"'):
            return None
        try:
            data = json.loads(answer+'}')
        except ValueError:
            return None
    if not isinstance(data,dict) or set(data)!={'target','value'}:
        return None
    target,value = data['target'],data['value']
    if not isinstance(target,str) or not isinstance(value,str):
        return None
    value = value.strip()
    old = options.get(target)
    if old is None or not value or len(value)>160 or value not in old['quote']:
        return None
    return dict(target=target,value=value)


def rank(scores):
    return np.lexsort((-np.arange(len(scores)),-scores))


def collect_requests(notes, rows, encoder):
    passages = encoder.encode_many([row['text'] for row in notes])
    requests, all_parts = [], {}
    seen = defaultdict(set)
    for row in rows:
        sequence = row['seq']
        if notes[sequence-1]['id']!=row['id']:
            raise ValueError('An extracted fact points to a different source')
        for fact in row['facts']:
            value = normalize_attribute(fact['value'])
            if sequence>1 and not seen[fact['key']]-{value}:
                query = encoder.encode(fact['attribute'])
                scores = passages[:sequence-1] @ query
                pool = rank(scores)[:POOL]
                requests.append((row,fact,query,scores,pool))
                for i in pool:
                    if i not in all_parts:
                        text = notes[i]['text']
                        all_parts[i] = [s.strip() for s in SENTENCE_BOUNDARY.split(text) if s.strip()] or [text]
            seen[fact['key']].add(value)
    if not requests:
        return []
    passages = list(dict.fromkeys(text for parts in all_parts.values() for text in parts))
    vectors = dict(zip(passages,encoder.encode_many(passages),strict=True))
    excerpts = {i:np.stack([vectors[s] for s in parts]) for i,parts in all_parts.items()}
    result = []
    for row,fact,query,scores,pool in requests:
        best = []
        for i in pool:
            match_scores = excerpts[i] @ query
            j = int(np.argmax(match_scores))
            score = (scores[i]+match_scores[j])/2
            best.append((score,i,all_parts[i][j]))
        candidates = sorted(sorted(best,reverse=True)[:TOP_CANDIDATES],key=lambda item:item[1])
        options = [dict(id=notes[i]['id'],turn=int(i)+1,text=excerpt) for _,i,excerpt in candidates]
        if any(option['turn']>=row['seq'] for option in options):
            raise ValueError('The candidate set includes a nonhistorical source')
        result.append(dict(persona=row['persona'],source=row['id'],at=row['seq'],key=fact['key'],
                           attribute=fact['attribute'],new_value=fact['value'],candidates=options))
    return result


def register(args, source):
    plan = dict(source['protocol'],backfill_code_sha256=file_hash(Path(__file__)),
                input_facts_sha256=file_hash(args.facts),backfill_encoder_sha256=EMBED_SHA,
                backfill_encoder_code_sha256=file_hash(args.encoder),backfill_writer_revision=MODEL_REVISION,
                backfill_writer_weights=list(SHARD_HASHES),backfill_prompt=PROMPT,
                backfill_batch=BATCH,backfill_output_tokens=OUTPUT_TOKENS,pool=POOL,
                top_candidates=TOP_CANDIDATES,
                backfill_scope='Search by grounded attribute only, at the new fact turn. Include only earlier '
                               'source excerpts. A recovered fact is visible from the turn that triggered recovery.')
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output/'protocol.json'
    if path.is_file() and read_json(path)!=plan:
        raise ValueError('The backfill run has a different registration')
    write_json(path,plan)
    return plan


def freeze_requests(args,source,plan):
    artifact = args.output/'candidates.json'
    if artifact.is_file():
        previous = read_json(artifact)
        if previous['protocol']!=plan:
            raise ValueError('Backfill candidates used a different registration')
        return previous['requests']
    by_persona = defaultdict(list)
    for row in source['rows']:
        if row['facts']:
            by_persona[row['persona']].append(row)
    limits = plan['limits']
    encoder = get_encoder(args.encoder)
    requests = []
    with args.data.open(encoding='utf-8') as data:
        for persona,line in enumerate(data):
            if persona not in by_persona:
                continue
            notes = list(user_notes(json.loads(line)))[:limits[str(persona)]]
            requests.extend(collect_requests(notes,sorted(by_persona[persona],key=lambda row:row['seq']),encoder))
            print('BACKFILL_CANDIDATES',persona,len(requests),flush=True)
    write_json(artifact,dict(protocol=plan,requests=requests))
    return requests


def combine(source,requests,replies):
    raw_rows = {(row['persona'],row['id']):dict(row,facts=list(row['facts'])) for row in source['rows']}
    occupied = {(r['persona'],r['id'],claim['key']) for r in raw_rows.values() for claim in r['facts']}
    decisions = []
    for request,answer in zip(requests,replies,strict=True):
        options = {r['id']:dict(turn=r['turn'],quote=r['text']) for r in request['candidates']}
        matched = parse_predecessor(answer,options)
        status = 'no_grounded_match'
        if matched is not None:
            target = matched['target']
            compound = (request['persona'],target,request['key'])
            if normalize_attribute(matched['value'])==normalize_attribute(request['new_value']):
                status = 'same_value'
            elif compound in occupied:
                status = 'duplicate'
            else:
                option = options[target]
                key = (request['persona'],target)
                dest = raw_rows.setdefault(key,dict(persona=request['persona'],id=target,seq=option['turn'],
                                                    status='backfilled',facts=[]))
                dest['facts'].append(dict(key=request['key'],attribute=request['attribute'],value=matched['value'],
                                          quote=option['quote'],available_at=request['at']))
                occupied.add(compound)
                status = 'backfilled'
        decisions.append(dict(request,answer=answer,match=matched,status=status))
    return list(raw_rows.values()),decisions


def experiment(args):
    source = read_json(args.facts)
    if (file_hash(args.data)!=DATA_SHA or source['protocol']['data_sha256']!=DATA_SHA
            or source['protocol']['writer_revision']!=MODEL_REVISION
            or source['protocol']['writer_weights']!=list(SHARD_HASHES)):
        raise ValueError('The backfill uses a different corpus or writer')
    plan = register(args,source)
    requests = freeze_requests(args,source,plan)
    messages = [json.dumps(dict(attribute=r['attribute'],earlier=r['candidates']),ensure_ascii=False) for r in requests]
    reader = get_reader(args)
    replies = reader.generate_many(PROMPT,messages,OUTPUT_TOKENS,BATCH) if messages else []
    rows,decisions = combine(source,requests,replies)
    input_tokens = sum(writer_input_size(reader.tokenizer,PROMPT,m) for m in dict.fromkeys(messages))
    summary = dict(base_input_tokens=source['summary']['input_tokens'],
                   input_tokens=source['summary']['input_tokens']+input_tokens,backfill_input_tokens=input_tokens,
                   backfill_requests=len(set(messages)),facts=sum(len(row['facts']) for row in rows),
                   backfill_statuses=dict(Counter(d['status'] for d in decisions)),
                   visible_output_tokens=source['summary']['visible_output_tokens']+
                   sum(len(reader.tokenizer(reply,add_special_tokens=False).input_ids) for reply in replies))
    write_json(args.output/'facts.json',dict(protocol=plan,summary=summary,rows=rows,decisions=decisions))
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--facts',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    experiment(parser.parse_args())
