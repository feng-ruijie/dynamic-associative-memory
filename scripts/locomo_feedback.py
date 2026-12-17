"""LoCoMo frozen-history feedback ablation. No inference, no network, no graph writes."""
from dataclasses import replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
import os
import sys

import numpy as np

if __package__:
    from scripts.usage_cocitation import trial
    from scripts.usage_cocitation.split import BASE, SOURCE, ROOT, digest, norm, read
else:
    # On SCNet use the code snapshot archived with the original experiment.
    import trial
    from split import BASE, SOURCE, ROOT, digest, norm, read

from associative_memory import retrieval
from associative_memory.budget import count_tokens, tokenizer_fingerprint
from associative_memory.usage_study import FrozenEdges, rewired

OLD = ROOT / 'runs/locomo-cocitation-4b-20261213'
BUDGETS = (512, 1024, 2000)
PRIMARY = ('bare', 'static', 'shown', 'cited', 'gold')
EXTRA = ('gold_seen', 'shuffled_gold', 'static_gold', 'combined',
         'gold_combined', 'gold_direct', 'gold_pair')
ARMS = PRIMARY + EXTRA
SEED = 20261214
LOCK = '10de1a48f77794828ee8acc83d28931174cd9394385367022e2b9054ba7213fb'
SPLIT = 'c0af2a786ccdc6dbf466daac8996be56ada1f1476cf8de7d3b480e1412dba332'
DATA = '79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4'


def now():
    return datetime.now().astimezone().isoformat()


def save(path, obj):
    with path.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(obj, stream, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        stream.write('\n')


def key(row):
    return row['ns'], row['index']


def verify_groups(groups):
    ids, texts = set(), set()
    for rows, n in zip(groups, [108, 36, 96], strict=True):
        if len(rows) != n:
            raise ValueError('Unexpected sample size')
        for r in rows:
            if set(r) != {'ns', 'index', 'question'}:
                raise ValueError('Question manifest must not include labels')
            q = norm(r['question'])
            if key(r) in ids or q in texts:
                raise ValueError('Duplicate or overlapping questions')
            ids.add(key(r))
            texts.add(q)


def inputs():
    assert digest(OLD/'lock.json') == LOCK and digest(OLD/'split.json') == SPLIT
    lock = read(OLD/'lock.json')
    spec = read(OLD/'protocol.json')
    assert digest(SOURCE) == read(OLD/'split.json')['dataset'] == DATA
    paths = {**lock['hashes'], **read(OLD/'split.json')['hashes'], **spec['code']}
    assert all(digest(OLD/f) == h for f, h in paths.items())
    train = read(OLD/'training-plan.json')['training']
    dev = read(OLD/'dev.json')
    test = read(OLD/'test.json')
    verify_groups([[x for rows in g.values() for x in rows] for g in (train, dev)] + [test])
    assert lock['gain'] == .12
    return train, test, paths


def evidence_ids(row, available):
    raw = row.get('evidence', [])
    # Invalid ID lists do not contribute partial supervision. Keep the clock step.
    valid = bool(raw) and isinstance(raw, list) and all(isinstance(s, str) and s in available for s in raw)
    return sorted(set(raw)) if valid else []


def annotated_event(e, target, visible_only):
    ids = sorted(set(target) & set(e.shown)) if visible_only else sorted(set(target))
    # Only the oracle may consult the complete training references. Keep the
    # actual visible IDs in the original event and in the separate fit log.
    allowed = e.shown if visible_only else tuple(dict.fromkeys((*e.shown, *ids)))
    return replace(e, shown=allowed, cited=tuple(ids))


def fit(train):
    history = read(OLD/'history.json')
    allowed = {key(q) for group in train.values() for q in group}
    # The source is one JSON file. Extract only support question texts and IDs.
    labels = {(s['sample_id'], i): (q['question'], q.get('evidence', []))
              for s in read(SOURCE) for i, q in enumerate(s['qa']) if (s['sample_id'], i) in allowed}
    assert len(labels) == len(allowed) == 108
    result = {}
    for ns, questions in train.items():
        with trial.scenario(OLD, ns, 'support') as (db, _, cfg):
            nodes = db.list_nodes(ns)
            lookup = {s: n['memory_id'] for n in nodes for s in n['source_ids']}
            assert len(nodes) == len(lookup) and all(len(n['source_ids']) == 1 for n in nodes)
            events = [trial.CitationEvent(**e) for e in history[ns]['events']]
            records, full, seen = [], [], []
            for q, e in zip(questions, events, strict=True):
                text, raw = labels[key(q)]
                assert (e.namespace, int(e.event_id), e.query) == (ns, q['index'], q['question'])
                assert text == e.query and set(e.shown) <= set(lookup.values())
                refs = evidence_ids({'evidence': raw}, lookup)
                target = [lookup[s] for s in refs]
                full.append(annotated_event(e, target, False))
                seen.append(annotated_event(e, target, True))
                records.append(dict(**q, raw=raw, valid=bool(refs), gold=full[-1].cited,
                                    gold_seen=seen[-1].cited, cited=e.cited, shown=e.shown))
            assert len(events) == 36
            for name in ('shown', 'cited'):
                assert trial.usage_edges(events, cfg, name) == history[ns]['edges'][name]
            start = perf_counter()
            edges = dict(gold=trial.usage_edges(full, cfg), gold_seen=trial.usage_edges(seen, cfg))
            seconds = perf_counter()-start
            edges['shuffled_gold'], audit = rewired(edges['gold'], SEED, 500)
            result[ns] = dict(records=records, source_map=lookup, edges=edges, rewiring=audit,
                              edge_seconds=seconds, config=cfg.to_dict(),
                              counts={k: len(v) for k, v in edges.items()} |
                                     {k: len(history[ns]['edges'][k]) for k in ('shown','cited')})
            print('fit', ns, result[ns]['counts'], flush=True)
    return result


def protocol(out):
    train, test, paths = inputs()
    hashes = {str(p.relative_to(ROOT).as_posix()):digest(p)
              for ns in train for p in [BASE/'project'/ns/f for f in
                  ('build.json','graph.sqlite','documents.npz','queries.npz')]}
    for mod in ('retrieval','evidence','budget','usage_study','store','config','model_cache','embedding'):
        f = ROOT/'associative_memory'/(mod+'.py')
        hashes[f.relative_to(ROOT).as_posix()] = digest(f)
    plan = dict(registered=now(), engine=digest(Path(__file__)), dataset=DATA, original=paths,
                original_lock=LOCK, original_split=SPLIT, dependencies=hashes,
                tokenizer=tokenizer_fingerprint(), budgets=BUDGETS, seed=SEED,
                primary=PRIMARY, extra=EXTRA, gain=.12, train=108, dev=36, test=len(test),
                objective='Diagnostic on an already studied cohort. No tuning. Per-question macro source recall '
                          'and all-sources-found on valid questions. Count ties/wins/losses at every budget.',
                comparisons='C/D/E use the identical original usage propagator, no content links. Compare E with D '
                            'and A; static_gold vs static adds identical usage to the original content graph. '
                            'Also compare model and gold under the frozen query-conditioned pipeline.',
                history='Same 108 logged 2000-token support exposures across all budgets. Gold may supply unseen '
                        'training sources. Gold_seen is restricted to actual exposures. Skip entire invalid lists. '
                        'Dev never used for fitting. Test labels joined only after retrieval seal.',
                costs=dict(new_llm_calls=0, new_embedding_calls=0, new_graph_build_calls=0,
                           api_cny=0, input_tokens=0, output_tokens=0,
                           reuse='Frozen Qwen3-Embedding-0.6B BF16 vectors, DeepSeek notes and Qwen3.5-4B '
                                 'BF16 support citations. Retrieval only; no answer/judge or DCU rental estimate.'),
                environment=dict(python=sys.version, numpy=np.__version__,
                                 threads=os.environ.get('OPENBLAS_NUM_THREADS')))
    save(out/'plan.json', plan)
    t = perf_counter()
    trained = fit(train)
    save(out/'fit.json', trained)
    save(out/'frozen.json', dict(time=now(), plan=digest(out/'plan.json'), fit=digest(out/'fit.json'),
                                 seconds=perf_counter()-t))


def get_ranks(db, enc, cfg, ns, query, notes, raw, edges):
    engine = retrieval.Retriever(db, enc, cfg)
    cosine = engine._similarities(query, notes, False)
    scores = retrieval.hybrid_scores(query, notes, raw, enc, cosine)
    with patch.object(retrieval.Retriever, '_similarities', return_value=cosine), patch.object(
            retrieval, 'hybrid_scores', return_value=scores):
        results = dict(bare=engine.retrieve('bare', query),
                       static=engine.retrieve(ns+'__compact_paired', query))
        def dynamic(key):
            view = FrozenEdges(db, 'history', edges[key])
            return retrieval.Retriever(view, enc, cfg).retrieve('history', query)
        results['static_gold'] = dynamic('gold')
        with patch.object(db, 'list_semantic_edges', return_value=[]):
            for name in ('shown', 'cited', 'gold', 'gold_seen', 'shuffled_gold'):
                results[name] = dynamic(name)
    assert all(v['seeds'] == results['bare']['seeds'] for v in results.values())
    return scores, results


def variants(q, ns, db, enc, cfg, notes, raw, edges, histories, contexts):
    query = q['question']
    scores, ranks = get_ranks(db, enc, cfg, ns, query, notes, raw, edges)
    base = ranks['bare']
    seeds = {s:scores[s] for s in base['seeds']}
    active = {name:h.activate(ns, query, seeds) for name,h in histories.items()}
    gd, gp, _ = active['gold']
    md, mp, _ = active['cited']
    scores_by_arm = {name:{r['memory_id']:r['score'] for r in rows['ranked']} for name,rows in ranks.items()}
    packed = {}
    for n in BUDGETS:
        local = replace(cfg, budget_tokens=n)
        arms, cache = {}, {}
        def collect(values):
            order = tuple(sorted(values, key=lambda k: (-values[k], k)))
            if order not in cache:
                cache[order] = trial.pack(values, notes, raw, local)
            return cache[order]
        for name, values in scores_by_arm.items():
            ctx = collect(values)
            if n == 2000:
                assert ctx == trial.brief(ranks[name])
            arms[name] = ctx
        for name, direct, pair in [('combined',md,mp),('gold_combined',gd,gp),
                                   ('gold_direct',gd,{}),('gold_pair',{},gp)]:
            values, additions = trial.rerank(base['ranked'], scores, arms['bare']['selected_ids'], direct, pair, .12)
            arms[name] = dict(**collect(values), promoted=additions)
        assert set(arms) == set(ARMS)
        for r in arms.values():
            assert r['context_tokens'] <= n and len(r['context'].encode()) <= local.budget_bytes
            assert contexts.setdefault(r['context_hash'], r['context']) == r['context']
        packed[str(n)] = {name:{k:v for k,v in arms[name].items() if k!='context'} for name in ARMS}
    used = {r['memory_id']:[p['seed_id'] for p in r['paths'] if p['kind']=='usage']
            for r in ranks['gold']['ranked'] if r['usage_score'] > 0}
    return dict(**q, seeds=seeds, gold_usage_paths=used, gold_activations=active['gold'][2],
                arms=packed)


def frozen(out):
    lock = read(out/'frozen.json')
    assert digest(out/'plan.json') == lock['plan'] and digest(out/'fit.json') == lock['fit']
    assert read(out/'plan.json')['engine'] == digest(Path(__file__))
    return read(out/'fit.json')


def retrieve(out, ns):
    start = perf_counter()
    train, test, _ = inputs()
    fit_ns = frozen(out)[ns]
    h = read(OLD/'history.json')[ns]
    events = [trial.CitationEvent(**e) for e in h['events']]
    gold = [annotated_event(e, row['gold'], False) for e,row in zip(events, fit_ns['records'], strict=True)]
    edges = dict(**fit_ns['edges'], shown=h['edges']['shown'], cited=h['edges']['cited'])
    contexts, rows = {}, []
    with trial.scenario(OLD,ns,'test') as (db,enc,cfg):
        assert cfg.to_dict() == fit_ns['config']
        with np.load(trial.check(OLD,'candidate_queries.npz'),allow_pickle=False) as z:
            enc.memory.update(zip(z['texts'].tolist(), z['vectors'], strict=True))
        histories = {k:trial.CitationHistory(v,enc,cfg.retention) for k,v in [('gold',gold),('cited',events)]}
        notes = {n['memory_id']:n for n in db.list_nodes(ns)}
        raw = {s['interaction_id']:s for s in db.list_raw(ns)}
        assert set(raw) == set(fit_ns['source_map'])
        exact = lru_cache(maxsize=8192)(count_tokens)
        with patch.object(retrieval,'count_tokens',exact), patch.object(trial,'count_tokens',exact):
            for q in test:
                if q['ns'] != ns:
                    continue
                before = perf_counter()
                row = variants(q,ns,db,enc,cfg,notes,raw,edges,histories,contexts)
                row['seconds'] = perf_counter()-before
                rows.append(row)
                if len(rows)%4 == 0:
                    print(now(), ns, len(rows), 'elapsed', round(perf_counter()-start,2), flush=True)
        assert len(rows) == 32
    save(out/(ns+'.json'), dict(rows=rows,contexts=contexts,seconds=perf_counter()-start,
                                finished=now(), frozen=digest(out/'frozen.json')))


def seal(out):
    train, test, _ = inputs()
    fitted = frozen(out)
    hashes = {}
    seen = {}
    for ns in fitted:
        path = out/(ns+'.json')
        obj = read(path)
        assert obj['frozen'] == digest(out/'frozen.json')
        for r in obj['rows']:
            assert r['ns']==ns and key(r) not in seen
            seen[key(r)] = r['question']
            assert set(r['arms']) == set(map(str,BUDGETS))
            for b,arms in r['arms'].items():
                assert set(arms) == set(ARMS)
                for a in arms.values():
                    assert a['context_hash'] in obj['contexts'] and a['context_tokens']<=int(b)
        hashes[path.name] = digest(path)
    assert seen == {key(q):q['question'] for q in test}
    save(out/'sealed.json',dict(time=now(), files=hashes, frozen=digest(out/'frozen.json'),
                                queries=len(seen), selections=len(seen)*len(BUDGETS)*len(ARMS)))


if __name__=='__main__':
    assert __debug__
    folder = Path(sys.argv[1]).resolve()
    stage = sys.argv[2]
    print(now(),stage,'start',flush=True)
    if stage=='retrieve':
        retrieve(folder,sys.argv[3])
    else:
        {'protocol':protocol, 'seal':seal}[stage](folder)
    print(now(),stage,'done',flush=True)
