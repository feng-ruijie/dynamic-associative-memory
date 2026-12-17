"""Rerank stable-fact and preference evidence with semantic and term retrieval."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from associative_memory.cli import read_json, write_json
from associative_memory.fact_retrieval import RANK_OFFSET
from associative_memory.live_memory import render_turn
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_automatic_links_trial import get_reader
from scripts.live_memory_trial import file_hash
from scripts.live_nonchange_baseline import COHORT_SHA, DATA_SHA, load_sample, pack, reader_pins, score
from scripts.live_version_holdout_trial import CANDIDATES
from scripts.memconflict_pool_audit import tokens


def ranks(scores):
    order = sorted((i for i, value in enumerate(scores) if value > 0), key=lambda i: (float(scores[i]), i), reverse=True)
    return order[:CANDIDATES]


def fuse(*orders):
    scores = defaultdict(float)
    for order in orders:
        for rank, item in enumerate(order, 1):
            scores[item] += 1 / (RANK_OFFSET + rank)
    return sorted(scores, key=lambda item: (scores[item], item), reverse=True)[:CANDIDATES]


def run(args):
    from rank_bm25 import BM25Okapi

    cases, histories = load_sample(args.protocol, args.data)
    settings = dict(cohort_sha256=COHORT_SHA, data_sha256=DATA_SHA, code_sha256=file_hash(Path(__file__)),
                    common_sha256=file_hash(Path('scripts/live_nonchange_baseline.py')),
                    encoder_code_sha256=file_hash(args.encoder), encoder_sha256=EMBED_SHA,
                    method='Rank fusion of original semantic order and BM25 on the same causal user turns',
                    offset=RANK_OFFSET, candidates=CANDIDATES, **reader_pins(args.model_dir))
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / 'protocol.json'
    if protocol.exists() and read_json(protocol) != settings:
        raise ValueError('The registered hybrid settings changed')
    write_json(protocol, settings)
    encoder, reader = get_encoder(args.encoder), get_reader(args)
    rows = []
    indexing_seconds = 0.0
    retrieval_seconds = 0.0
    for persona, notes in histories.items():
        start = perf_counter()
        documents = [tokens(n['text']).split() for n in notes]
        vectors = encoder.encode_many(['\n' + n['text'] for n in notes])
        evidence = [dict(seq=i, sources=[n['id']], text=render_turn(dict(turn_id=n['id'], seq=i,
                         topic='', content=n['text']))) for i, n in enumerate(notes, 1)]
        indexing_seconds += perf_counter() - start
        start = perf_counter()
        lexical = {}
        for case in cases:
            if case['persona'] != persona:
                continue
            cutoff = case['boundary']
            if cutoff not in lexical:
                lexical[cutoff] = BM25Okapi(documents[:cutoff])
            semantic = ranks(vectors[:cutoff] @ encoder.encode(case['question']))
            literal = ranks(lexical[cutoff].get_scores(tokens(case['question']).split()))
            chosen = fuse(semantic, literal)
            rows.extend(pack(case, [evidence[i] for i in chosen], reader.tokenizer, 'hybrid'))
        retrieval_seconds += perf_counter() - start
        print('HYBRID_RETRIEVED', persona, len(rows), flush=True)
    summary = score(rows, reader)
    cost = dict(writer_requests=0, writer_input_tokens=0, writer_output_tokens=0,
                index_seconds=indexing_seconds, retrieval_seconds=retrieval_seconds)
    write_json(args.output / 'results.json', dict(protocol=settings, summary=summary, rows=rows, creation_cost=cost))
    print('HYBRID_DONE', summary, flush=True)


if __name__ == '__main__':
    cmd = argparse.ArgumentParser(description=__doc__)
    for field in ('protocol', 'data', 'encoder', 'model-dir', 'output'):
        cmd.add_argument('--'+field, type=Path, required=True)
    run(cmd.parse_args())
