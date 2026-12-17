"""Frozen, within-question crossover on previously unused Chinese scenarios."""
from collections import Counter
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import sys
from time import perf_counter

import numpy as np

from associative_memory.budget import tokenizer_fingerprint
from associative_memory.cli import read_json, write_json
from associative_memory.config import Config
from associative_memory.full_demo import answer_metrics
from associative_memory.model_cache import SemanticEncoder, canonical
from associative_memory.retrieval import Retriever
from associative_memory.store import Store
from associative_memory.usage_data import ORDERS, digest
from associative_memory.usage_study import FrozenEdges, rewired
if __package__:
    from . import usage_bf16_build as backend
else:
    import usage_bf16_build as backend


ARMS = ('static', 'dynamic', 'gated', 'static_plus', 'shuffled', 'shuffled_gated')
BUDGETS = (128, 512)
PROMPT = ('只根据给出的记录回答问题。仅输出问题所求的简短值，不解释、不输出编号。'
          '如果证据不足以确定答案，回答“未知”。')
SUPPORT = ('A', 'B')


def inputs(out):
    scenes = {s['namespace_id'] for s in backend.load_facts(out/'facts.txt')['namespaces']}
    history, tests = {}, {}
    for line in (out/'supports.txt').read_text(encoding='utf-8').splitlines():
        ns, a, b, c, d, e, f, common = line.split(' | ')
        if ns in history or len({a, b, c, d, e, f, common}) != 7:
            raise ValueError(ns)
        history[ns] = dict(A=[a, b, c, common], B=[d, e, f, common])
    for line in (out/'questions.txt').read_text(encoding='utf-8').splitlines():
        ns, group, a, b = line.split(' | ')
        if ns in tests:
            raise ValueError(ns)
        tests[ns] = {}
        for topic, item in zip(SUPPORT, (a, b)):
            question, answer = item.split(' / ')
            tests[ns][topic] = dict(question=question, reference=answer, group=group,
                                    gold=['r01','r02','r03'] if topic == 'A' else ['r04','r05','r06'])
    qs = [q['question'] for scene in tests.values() for q in scene.values()]
    prior = {q for scene in history.values() for h in scene.values() for q in h}
    if (scenes != set(history) or scenes != set(tests) or len(scenes) != 18
            or len(set(qs)) != 36 or set(qs) & prior
            or Counter(t['A']['group'] for t in tests.values()) != {'near': 9, 'distinct': 9}):
        raise ValueError('Invalid split or repeated question')
    return history, tests


def primary_links(static):
    """Use only traversed content links from the first seed. Pairs are undirected."""
    if not static['seeds']:
        return set()
    first = static['seeds'][0]
    return {tuple(sorted((first, r['memory_id']))) for r in static['ranked']
            if any(p['kind'] == 'semantic' and p['seed_id'] == first for p in r['paths'])}


def variants(static, edges, shuffled, cfg):
    allowed = primary_links(static)
    def keep(items):
        return [e for e in items if (e['node_lo'], e['node_hi']) in allowed]
    fixed = [dict(node_lo=a, node_hi=b, weight=cfg.learning_rate) for a,b in sorted(allowed)]
    return dict(dynamic=edges, gated=keep(edges), static_plus=fixed,
                shuffled=shuffled, shuffled_gated=keep(shuffled))


def compare(db, encoder, ns, cfg, questions, support, run):
    engine = Retriever(db, encoder, cfg)
    rid = run+'-dynamic'
    sid = run+'-static'
    for mode in ('static', 'dynamic'):
        db.create_run(run+'-'+mode, ns, mode, cfg.to_dict())
    events = []
    t0 = perf_counter()
    for i, q in enumerate(support):
        result = engine.retrieve(rid, q)
        if i == 0 and result['ranked'] != engine.retrieve(sid, q)['ranked']:
            raise ValueError('Nonempty initial state')
        db.record_event(rid, dict(result, phase='support', event_id=f's{i}'))
        events.append(result)
    elapsed = perf_counter()-t0
    edges = db.list_usage_edges(rid)
    shuffled, audit = rewired(edges, run.rsplit('-', 1)[0]+'-swap', 150)
    frozen = db.state_hash(ns, rid)
    trace = dict(run=run, support_seconds=elapsed, events=events, edges=edges, shuffled=shuffled, audit=audit)
    rows = []
    for topic, q in questions.items():
        static = engine.retrieve(sid, q)
        views = variants(static, edges, shuffled, cfg)
        rows.append(dict(topic=topic, arm='static', result=static))
        for method, view in views.items():
            result = Retriever(FrozenEdges(db, rid, view), encoder, cfg).retrieve(rid, q)
            if (result['pre_step'] != 4 or result['seeds'] != static['seeds']
                    or result['context_tokens'] > cfg.budget_tokens
                    or len(result['selected_ids']) > cfg.max_selected_nodes):
                raise ValueError('Clock, seed or budget violation')
            if not view and result['ranked'] != static['ranked']:
                raise ValueError('Empty graph differs from static')
            rows.append(dict(topic=topic, arm=method, result=result))
    if frozen != db.state_hash(ns, rid):
        raise ValueError('Question updated state')
    trace['state_hash'] = frozen
    return trace, rows


def register(out):
    cfg = Config(direct_k=6, seed_k=2, max_selected_nodes=3, budget_tokens=128, budget_bytes=16000,
                 tokenizer_sha256=tokenizer_fingerprint(), encoder_id=SemanticEncoder.model_id,
                 embedding_digest=backend.WEIGHTS[0], evidence_layout='compact', beta_semantic=.12)
    if cfg.tokenizer_sha256 != '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42':
        raise ValueError('Tokenizer changed')
    paths = [out/n for n in ('facts.txt', 'questions.txt', 'supports.txt')]
    paths.extend([Path(__file__), Path(backend.__file__)])
    paths.extend(Path('associative_memory')/(n+'.py') for n in
                 ('retrieval','store','usage_study','evidence','model_cache','budget','formation','full_demo'))
    plan = dict(config=cfg.to_dict(), arms=list(ARMS), orders=list(map(list, ORDERS)), budgets=list(BUDGETS),
                sha256={p.name: digest(p) for p in paths}, reader_prompt=PROMPT, weights=backend.WEIGHTS,
                generation=dict(thinking=False, sampling=False, limits=list(backend.LIMITS), window=backend.WINDOW),
                design='18 new synthetic scenarios. Interleaved chains 1-2-3 and 4-5-6. Four early requests '
                       'per history, last request in canonical order common to both. Each question follows '
                       'each history. Three orders are repeated measures. Freeze after support. No label updates.',
                primary='128 tokens. Mean gold source recall per query. Dynamic and gated vs static. '
                        'Compare matched and opposite histories within question. Bootstrap by scenario within '
                        'near and distinct groups (10000 samples, seed 42). Report both gains and losses.',
                gate='Only retain co-selection edges also traversed as semantic links from first seed. '
                     'Chosen using previous 36 test questions. All methods share unchanged original support training.',
                controls='Static_plus assigns weight 0.1 to every first seed semantic link, regardless of history. '
                         'Shuffling preserves degree and weight multiset. 512 tokens changes only token cap.',
                secondary='Complete evidence. Greedy 4B short answers at 128 tokens, order 0 only, '
                          'static/dynamic/gated/static_plus, normalized exact match and character F1.')
    target = out/'protocol.json'
    if target.exists():
        if read_json(target) != plan:
            raise ValueError('Protocol changed')
    else:
        write_json(target, plan)
        (out/'registered.txt').write_text(backend.now(), encoding='utf-8')
    return cfg


def retrieve(out, cfg, history, tests):
    build = read_json(out/'build.json')
    snapshot = out/'automatic.sqlite'
    if (build['snapshot'] != digest(snapshot) or build['facts'] != digest(out/'facts.txt')
            or build['script'] != digest(Path(backend.__file__)) or build['weights'] != backend.WEIGHTS):
        raise ValueError('Invalid construction')
    encoder = SemanticEncoder(None)
    with np.load(out/'documents.npz') as data:
        encoder.memory.update(zip(data['texts'].tolist(), data['vectors']))
    prompts = [q for scene in history.values() for h in scene.values() for q in h]
    prompts.extend(q['question'] for scene in tests.values() for q in scene.values())
    # Let the original SemanticEncoder supply the exact instruction and cache key.
    class Preload:
        def embed(self, texts):
            return np.zeros((len(texts), 1))
    probe = SemanticEncoder(Preload())
    for q in prompts:
        probe.encode(q)
    if not (out/'queries.npz').exists():
        model, tok, info = backend.load(backend.ENC)
        if info != build['encoder']:
            raise ValueError('Embedding model changed')
        backend.embed(model, tok, list(probe.memory), out, 'queries')
    with np.load(out/'queries.npz') as data:
        encoder.memory.update(zip(data['texts'].tolist(), data['vectors']))
    brief = []
    with (closing(sqlite3.connect(snapshot.resolve().as_uri()+'?mode=ro', uri=True)) as source,
          Store(':memory:') as db, (out/'supports.jsonl').open('x', encoding='utf-8') as traces,
          (out/'retrieval.jsonl').open('x', encoding='utf-8') as raw):
        source.backup(db.conn)
        for ns, histories in history.items():
            questions = {topic: item['question'] for topic, item in tests[ns].items()}
            for earlier, prior in histories.items():
                for order, perm in enumerate(ORDERS):
                    for budget in BUDGETS:
                        rid = f'{ns}-{earlier}-{order}-{budget}'
                        trace, rows = compare(db, encoder, ns, replace(cfg, budget_tokens=budget),
                                              questions, [prior[i] for i in perm], rid)
                        traces.write(canonical(trace)+'\n')
                        for row in rows:
                            r = row['result']
                            raw.write(canonical(dict(run=rid, **row))+'\n')
                            topic = row['topic']
                            brief.append(dict(run=rid, scenario=ns, topic=topic, history=earlier, order=order,
                                              budget=budget, arm=row['arm'], matched=topic==earlier,
                                              sources=r['source_ids'], tokens=r['context_tokens'], context=r['context']))
            print(ns, len(brief), 'retrievals', flush=True)
    if build['snapshot'] != digest(snapshot):
        raise ValueError('Source graph changed')
    write_json(out/'decisions.json', brief)


def answer(out, tests):
    selected = [r for r in read_json(out/'decisions.json') if r['order'] == 0
                and r['budget'] == 128 and r['arm'] in ARMS[:4]]
    prompts = [[dict(role='system', content=PROMPT),
                dict(role='user', content='记录：\n'+r['context']+'\n问题：'+tests[r['scenario']][r['topic']]['question'])]
               for r in selected]
    model, tok, info = backend.load(backend.LLM)
    if info != read_json(out/'build.json')['model']:
        raise ValueError('Reader changed')
    answers = backend.respond(model, tok, 'answer', prompts, out, batch=12)
    for r, prediction in zip(selected, answers, strict=True):
        spec = tests[r['scenario']][r['topic']]
        r.update(prediction=prediction, **spec, **answer_metrics(prediction, [spec['reference']]))
    write_json(out/'answers.json', selected)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    start = perf_counter()
    config = register(folder)
    prior, questions = inputs(folder)
    if sys.argv[2] == 'retrieve':
        retrieve(folder, config, prior, questions)
    elif sys.argv[2] == 'answer':
        answer(folder, questions)
    elif sys.argv[2] != 'register':
        raise ValueError(sys.argv[2])
    print(sys.argv[2], 'complete', perf_counter()-start, backend.now())
