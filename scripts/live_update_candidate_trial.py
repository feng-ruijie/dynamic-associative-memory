"""Compare write-time retrieval using whole messages and their clauses."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from associative_memory.cli import read_json, write_json
from associative_memory.revision_write import MATCH_EXCERPT_LENGTH
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_budget_sweep_audit import answer_mentions
from scripts.live_memory_trial import file_hash
from scripts.memconflict_pool_audit import tokens, user_notes
from scripts.memconflict_revision_trial import DATA_SHA


WIDTH = 6
RERANK_POOL = 48
CLAUSE_LIMIT = 8
CLAUSE_BOUNDARY = re.compile(r'(?<=[.!?])\s+|[;；\n]+|,\s+|\s+(?:and|but)\s+', re.IGNORECASE)
ARMS = ('offered', 'whole_semantic', 'message_clauses', 'clause_rerank')


def clauses(text):
    parts = [part.strip(' ,;') for part in CLAUSE_BOUNDARY.split(text)]
    meaningful = dict.fromkeys(part for part in parts if len(part.split()) >= 4)
    return list(meaningful)[:CLAUSE_LIMIT] or [text.strip()]


def rank(scores):
    return np.lexsort((-np.arange(len(scores)), -scores))


def compare_stream(notes, requests, encoder):
    index = {row['id']:i for i,row in enumerate(notes)}
    docs = ['\n'+row['text'] for row in notes]
    vectors = encoder.encode_many(docs)
    parts = {row['id']:clauses(notes[index[row['id']]]['text']) for row in requests}
    encoder.encode_many(['\n'+part for values in parts.values() for part in values])
    proposals, source_parts = [], {}
    for request in requests:
        end = index[request['id']]
        if end+1 != request['seq'] or not end:
            raise ValueError('The candidate request is not at its registered turn')
        previous = vectors[:end]
        full = previous @ encoder.encode(notes[end]['text'].strip())
        queries = encoder.encode_many(['\n'+part for part in parts[request['id']]])
        related = np.maximum(full,(previous @ queries.T).max(axis=1))
        pool = rank(related)[:RERANK_POOL]
        for basis in pool:
            if basis not in source_parts:
                source_parts[basis] = clauses(notes[basis]['text'])
        proposals.append((request,queries,full,related,pool))

    texts = list(dict.fromkeys('\n'+part for values in source_parts.values() for part in values))
    lookup = dict(zip(texts,encoder.encode_many(texts),strict=True))
    source_vectors = {i:np.stack([lookup['\n'+part] for part in values]) for i,values in source_parts.items()}
    result = []
    for request,queries,full,related,pool in proposals:
        reranked = sorted(pool,key=lambda i:(-(related[i] + (source_vectors[i] @ queries.T).max()),-i))
        streams = dict(offered=request['sources'],whole_semantic=[notes[i]['id'] for i in rank(full)[:WIDTH]],
                       message_clauses=[notes[i]['id'] for i in pool[:WIDTH]],
                       clause_rerank=[notes[i]['id'] for i in reranked[:WIDTH]])
        if any(len(set(v)) != len(v) or any(index[s]>=index[request['id']] for s in v) for v in streams.values()):
            raise ValueError('Candidate list contains duplicates or an unseen turn')
        result.append(dict(persona=request['persona'],id=request['id'],sources=streams))
    return result


def audit(reference, proposed, histories):
    by_request = {(item['persona'],item['id']):item for item in proposed}
    rows = []
    for entry in reference['protocol']['episodes']:
        persona = entry['persona']
        for i in (1,2):
            old, new = entry['witnesses'][i-1:i+1]
            proposed_row = by_request.get((persona,new))
            arms = {}
            if proposed_row is not None:
                for name, sources in proposed_row['sources'].items():
                    value = entry['values'][i-1]
                    arms[name] = dict(exact_source=old in sources,
                                      old_value=any(answer_mentions(tokens(histories[persona][source][:MATCH_EXCERPT_LENGTH]),value)
                                                    for source in sources))
            rows.append(dict(persona=persona,field=entry['field'],old=old,new=new,reviewed=proposed_row is not None,arms=arms))
    counts = {name:dict(exact_source=sum(row['arms'].get(name,{}).get('exact_source',False) for row in rows),
                        old_value=sum(row['arms'].get(name,{}).get('old_value',False) for row in rows)) for name in ARMS}
    return dict(transitions=len(rows),reviewed=sum(row['reviewed'] for row in rows),counts=counts,rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--candidates',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    prepared = read_json(args.candidates)
    reference = read_json(args.reference)
    if file_hash(args.data)!=DATA_SHA or prepared['protocol']['reference_sha256']!=file_hash(args.reference):
        raise ValueError('Candidate audit inputs differ from the original run')
    plan = dict(data_sha256=DATA_SHA,code_sha256=file_hash(Path(__file__)),encoder_sha256=EMBED_SHA,
                encoder_code_sha256=file_hash(args.encoder),candidates_sha256=file_hash(args.candidates),
                reference_sha256=file_hash(args.reference),limit=WIDTH,rerank_pool=RERANK_POOL,
                max_clauses=CLAUSE_LIMIT,arms=list(ARMS),scope='All original reviewed requests. Candidate selection '
                      'does not receive the annotated link or its value. Exposure uses the originally offered excerpt size.')
    limits = {int(k):n for k,n in prepared['protocol']['limits'].items()}
    histories, proposed = {}, []
    encoder = get_encoder(args.encoder)
    with args.data.open(encoding='utf-8') as source:
        for persona,line in enumerate(source):
            if persona not in limits:
                continue
            notes = list(user_notes(json.loads(line)))[:limits[persona]]
            requests = [row for row in prepared['candidates'] if row['persona']==persona]
            histories[persona] = {r['id']:r['text'] for r in notes}
            if requests:
                proposed.extend(compare_stream(notes,requests,encoder))
            print('COMPARED',persona,len(requests),len(proposed),flush=True)
    if len(proposed) != len(prepared['candidates']):
        raise ValueError('Not all registered requests were compared')
    result = audit(reference,proposed,histories)
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/'candidate_audit.json',dict(protocol=plan,audit=result,candidates=proposed))
    print(result['transitions'],result['reviewed'],result['counts'],flush=True)
