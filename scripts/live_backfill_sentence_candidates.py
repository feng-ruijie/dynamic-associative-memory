"""Compare a full sentence search with the coarse source shortlist for backfill."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from associative_memory.cli import read_json, write_json
from associative_memory.fact_extraction import SENTENCE_BOUNDARY
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_atomic_backfill_trial import rank
from scripts.live_budget_sweep_audit import answer_mentions
from scripts.live_memory_trial import file_hash
from scripts.memconflict_pool_audit import tokens, user_notes
from scripts.memconflict_revision_trial import DATA_SHA


def sentence_search(notes, queries, encoder, limit):
    chunks = [[p.strip() for p in SENTENCE_BOUNDARY.split(row['text']) if p.strip()] or [row['text']]
              for row in notes]
    starts = np.concatenate(([0],np.cumsum([len(parts) for parts in chunks])))
    vectors = encoder.encode_many([text for parts in chunks for text in parts])
    results = []
    for request in queries:
        visible = request['at']-1
        if not 0<visible<len(notes) or notes[visible]['id']!=request['source']:
            raise ValueError('The request does not match a new source in the chronological archive')
        scores = vectors[:starts[visible]] @ encoder.encode(request['attribute'])
        scores_by_turn = np.maximum.reduceat(scores,starts[:visible])
        chosen = rank(scores_by_turn)[:limit]
        selected = []
        for raw in sorted(chosen):
            i = int(raw)
            j = int(np.argmax(scores[starts[i]:starts[i+1]]))
            selected.append(dict(id=notes[i]['id'],turn=i+1,text=chunks[i][j]))
        if any(r['turn']>=request['at'] for r in selected):
            raise ValueError('The sentence search exposed a later turn')
        results.append(dict(request,sentence_candidates=selected))
    return results


def coverage(reference, candidates):
    by_new = defaultdict(list)
    for row in candidates:
        by_new[row['persona'],row['source']].append(row)
    rows = []
    for e in reference['protocol']['episodes']:
        for i in (1,2):
            old,new = e['witnesses'][i-1:i+1]
            previous_value, current_value = e['values'][i-1:i+1]
            matching = [r for r in by_new[e['persona'],new]
                        if answer_mentions(tokens(r['new_value']),current_value)]
            row = dict(persona=e['persona'],field=e['field'],old=old,new=new,queried=bool(matching))
            for variant in ('candidates','sentence_candidates'):
                options = [opt for match in matching for opt in match[variant]]
                row[variant] = dict(source=any(opt['id']==old for opt in options),
                                    value=any(answer_mentions(tokens(opt['text']),previous_value) for opt in options))
            rows.append(row)
    summary = dict(transitions=len(rows),requests=len(candidates),queried=sum(r['queried'] for r in rows))
    for variant in ('candidates','sentence_candidates'):
        summary[variant] = {field:sum(row[variant][field] for row in rows) for field in ('source','value')}
    return summary,rows


def experiment(args):
    original = read_json(args.candidates)
    reference = read_json(args.reference)
    source = original['protocol']
    if (file_hash(args.data)!=DATA_SHA or source['data_sha256']!=DATA_SHA
            or source['reference_sha256']!=file_hash(args.reference)
            or source['backfill_encoder_code_sha256']!=file_hash(args.encoder)):
        raise ValueError('The candidate comparison requires the same archived inputs and encoder')
    plan = dict(code_sha256=file_hash(Path(__file__)),data_sha256=DATA_SHA,
                original_candidates_sha256=file_hash(args.candidates),reference_sha256=file_hash(args.reference),
                encoder_sha256=EMBED_SHA,encoder_code_sha256=file_hash(args.encoder),
                limit=source['top_candidates'],
                scope='Same write requests and candidate count. Score every earlier sentence against '
                      'the attribute, using the highest-scoring sentence per source. No annotated values '
                      'or sources enter candidate search.')
    args.output.mkdir(parents=True,exist_ok=True)
    registered = args.output/'protocol.json'
    if registered.is_file() and read_json(registered)!=plan:
        raise ValueError('The registered sentence comparison differs')
    write_json(registered,plan)
    grouped = defaultdict(list)
    for r in original['requests']:
        grouped[r['persona']].append(r)
    encoder = get_encoder(args.encoder)
    compared = []
    with args.data.open(encoding='utf-8') as data:
        for persona,line in enumerate(data):
            if persona not in grouped:
                continue
            notes = list(user_notes(json.loads(line)))[:source['limits'][str(persona)]]
            compared.extend(sentence_search(notes,grouped[persona],encoder,plan['limit']))
            print('SENTENCE_CANDIDATES',persona,len(compared),flush=True)
    if len(compared)!=len(original['requests']):
        raise ValueError('Not every registered write request was compared')
    summary,rows = coverage(reference,compared)
    write_json(args.output/'results.json',dict(protocol=plan,summary=summary,rows=rows,candidates=compared))
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--candidates',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    experiment(parser.parse_args())
