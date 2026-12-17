"""Exhaustive, label-assisted deletion bound on the frozen Chinese usage study."""
import argparse
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from statistics import mean
from time import perf_counter

from .cli import ROOT, read_json, write_json
from .config import Config
from .model_cache import SemanticEncoder
from .retrieval import Retriever
from .store import Store
from .usage_data import DATA, digest
from .usage_gate_replay import OfflineEmbeddingCache
from .usage_report import CONDITIONS, paired
from .usage_study import FrozenEdges, GRAPHS


RUN = ROOT / 'runs/usage_final/paired'
ARCHIVE = ROOT / 'benchmarks/reproduction/experiments/chinese-usage.json'
FIELDS = ('seeds', 'candidate_ids', 'ranked', 'selected_ids', 'source_ids', 'context', 'context_tokens')


def hashes(paths):
    return {p.resolve().relative_to(ROOT).as_posix(): digest(p) for p in paths}


def verify_inputs():
    archive = read_json(ARCHIVE)
    expected = {RUN / n: h for n, h in archive['summary']['files'].items()}
    expected[RUN.parent / 'build.json'] = archive['protocol']['build']
    expected.update({DATA / n: h for n, h in archive['build']['inputs'].items()})
    expected.update({Path(__file__).with_name(n): h for n, h in archive['protocol']['code'].items()})
    for path, checksum in expected.items():
        if digest(path) != checksum:
            raise ValueError(f'Frozen input changed: {path}')
    paths = [*expected, ARCHIVE, RUN / 'summary.json', RUN.parent / 'construction_calls.json',
             *(RUN / f'{g}.sqlite' for g in GRAPHS)]
    return hashes(paths)


def incident(edges, seeds):
    # Include neighbors below the degree cap too. Deletion can expose them.
    return [e for e in edges if e['node_lo'] in seeds or e['node_hi'] in seeds]


def delta(before, after, gold):
    old, new = set(before['source_ids']), set(after['source_ids'])
    return dict(added=sorted(new-old), displaced=sorted(old-new),
                recovered_gold=sorted((new-old) & gold), lost_gold=sorted((old-new) & gold))


def best_mask(trials):
    # Prefer the fewest deletions, then a stable numeric mask. No such choice at serving time.
    return max(range(len(trials)), key=lambda m: (trials[m]['hits'], m.bit_count(), -m))


def enumerate_case(db, encoder, cfg, static, dynamic, edges):
    ns = dynamic['scenario']
    stem = f"{ns}-{dynamic['order']}-"
    rid, query = stem+'dynamic', dynamic['question']
    if db.list_usage_edges(rid) != edges or db.get_run(rid)['support_step'] != 4:
        raise ValueError(f'History mismatch: {rid}')
    before = db.state_hash(ns, rid)
    gold = set(dynamic['gold_sources'])
    relevant = incident(edges, static['seeds'])
    full = (1 << len(relevant)) - 1
    trials, details = [], {}
    for mask in range(full+1):
        kept = [e for i, e in enumerate(relevant) if mask & (1 << i)]
        result = Retriever(FrozenEdges(db, rid, kept), encoder, cfg).retrieve(rid, query)
        if result['seeds'] != static['seeds'] or result['context_tokens'] > cfg.budget_tokens:
            raise ValueError('Seed or budget mismatch')
        for endpoint, saved in [(0, static), (full, dynamic)]:
            if mask == endpoint and any(result[k] != saved[k] for k in FIELDS):
                raise ValueError(f"Endpoint mismatch: {rid}/{dynamic['id']}/{saved['method']}")
        hits = len(gold.intersection(result['source_ids']))
        trials.append(dict(mask=mask, hits=hits, source_ids=result['source_ids'],
                           selected_ids=result['selected_ids'], tokens=result['context_tokens']))
        # Keep rankings for both endpoints and the current best, not every duplicate.
        if mask in (0, full) or mask == best_mask(trials):
            details[mask] = {k: result[k] for k in (*FIELDS, 'skipped')}
    if db.state_hash(ns, rid) != before:
        raise ValueError(f'Frozen state changed: {rid}')
    best = best_mask(trials)
    keys = ('graph', 'scenario', 'split', 'condition', 'order', 'id', 'question', 'reference', 'gold_sources')
    case = {k: dynamic[k] for k in keys}
    case.update(edges=relevant, trials=trials, seeds=static['seeds'])
    for name, mask in [('static', 0), ('dynamic', full), ('oracle', best)]:
        case[name] = dict(mask=mask, recall=trials[mask]['hits']/len(gold), **details[mask])
    case['dynamic_vs_static'] = delta(static, dynamic, gold)
    case['oracle_vs_dynamic'] = delta(dynamic, case['oracle'], gold)
    case['oracle_vs_static'] = delta(static, case['oracle'], gold)
    case['deleted_indices'] = [i for i in range(len(relevant)) if not best & (1 << i)]
    return case


def stats(rows):
    out = dict(scenarios=len({r['scenario'] for r in rows}), questions=len({r['id'] for r in rows}),
               pairs=len(rows), subsets=sum(len(r['trials']) for r in rows))
    for name in ('static', 'dynamic', 'oracle'):
        values = [r[name]['recall'] for r in rows]
        changes = [v-r['static']['recall'] for v, r in zip(values, rows)]
        out[name] = dict(recall_pct=100*mean(values), complete_pct=100*mean(v == 1 for v in values),
                         mean_tokens=mean(r[name]['context_tokens'] for r in rows),
                         better=sum(d > 0 for d in changes), same=changes.count(0), worse=sum(d < 0 for d in changes))
    out['oracle_over_both'] = sum(r['oracle']['recall'] > max(r['static']['recall'], r['dynamic']['recall'])
                                  for r in rows)
    out['all_subsets_same_recall'] = sum(len({t['hits'] for t in r['trials']}) == 1 for r in rows)
    out['incomplete_static_cannot_improve'] = sum(r['static']['recall'] == r['oracle']['recall'] < 1 for r in rows)
    out['oracle_minus_static_pp'] = out['oracle']['recall_pct'] - out['static']['recall_pct']
    return out


def summarize(rows):
    comparisons = [dict(id=r['id'], scenario=r['scenario'], method=m, order=r['order'],
                        condition=r['condition'], source_recall=r[m]['recall'], source_ids=r[m]['source_ids'])
                   for r in rows for m in ('static', 'dynamic')]
    return dict(**stats(rows), dynamic_vs_static=paired(comparisons),
                by_condition={c: stats([r for r in rows if r['condition'] == c]) for c in CONDITIONS},
                changed_questions=sorted({r['id'] for r in rows if r['dynamic']['recall'] != r['static']['recall']}),
                oracle_over_both_questions=sorted({r['id'] for r in rows if r['oracle']['recall'] >
                                                  max(r['dynamic']['recall'], r['static']['recall'])}))


def run(out):
    started, start = datetime.now().astimezone().isoformat(), perf_counter()
    inputs = verify_inputs()
    cfg = Config(**read_json(RUN/'protocol.json')['configuration'])
    cache = OfflineEmbeddingCache(cfg.embedding_digest)
    encoder = SemanticEncoder(cache)
    traces = read_json(RUN/'supports.json')
    old = {(r['graph'], r['id'], r['order'], r['method']): r for r in read_json(RUN/'retrieval.json')}
    out.mkdir(parents=True, exist_ok=False)
    tables = {}
    with (out/'cases.jsonl').open('x', encoding='utf-8') as stream:
        for graph in GRAPHS:
            rows = []
            uri = (RUN/f'{graph}.sqlite').as_uri() + '?mode=ro'
            with closing(sqlite3.connect(uri, uri=True)) as source, Store(':memory:') as db:
                source.backup(db.conn)
                db.conn.execute('PRAGMA query_only=ON')
                for (g, qid, order, method), row in old.items():
                    if g != graph or method != 'dynamic':
                        continue
                    static = old[g, qid, order, 'static']
                    history = traces[g][f"{row['scenario']}-{order}-"]
                    case = enumerate_case(db, encoder, cfg, static, row, history['edges'])
                    stream.write(json.dumps(case, ensure_ascii=False, allow_nan=False)+'\n')
                    rows.append(case)
            tables[graph] = {}
            for split in ('dev', 'test'):
                block = summarize([r for r in rows if r['split'] == split])
                if block['dynamic_vs_static'] != read_json(ARCHIVE)['summary'][graph][split]['paired']:
                    raise ValueError('Paired results did not reproduce')
                tables[graph][split] = block
                print(graph, split, block['subsets'], block['oracle'], flush=True)
    if inputs != verify_inputs() or any(not r['cached'] for r in cache.log):
        raise ValueError('Original study changed or cache miss')
    write_json(out/'vectors.json', cache.log)
    costs = [r for r in read_json(RUN.parent/'construction_calls.json') if not r['cached']]
    summary = dict(status='complete', started=started, finished=datetime.now().astimezone().isoformat(),
                   seconds=perf_counter()-start, config=cfg.to_dict(), inputs_sha256=inputs,
                   scope='Frozen evidence retrieval only. One bit per undirected seed-incident edge, '
                         'least significant bit first. Maximize gold hits separately per question and order. '
                         'The oracle is a hindsight bound only. All original endpoint rankings and contexts verified.',
                   units='Macro recall and complete in percent. Counts vs static are repeated pairs. '
                         'Dynamic delta in pp with stratified scene bootstrap, seed 42, 10000 draws.',
                   new_cost=dict(model_calls=0, input_tokens=0, output_tokens=0, build_seconds=0,
                                 cached_vectors=len(cache.log), failures=[]),
                   reused_build_uncached_calls=dict(models=read_json(RUN.parent/'build.json')['models'],
                       calls=len(costs), input_tokens=sum(r['prompt_tokens'] for r in costs),
                       output_tokens=sum(r['output_tokens'] for r in costs), summed_seconds=sum(r['seconds'] for r in costs)),
                   tables=tables, artifacts=hashes([Path(__file__), out/'cases.jsonl', out/'vectors.json']))
    write_json(out/'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
