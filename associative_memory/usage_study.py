"""Paired, frozen retrieval after four simulated uses of each scenario."""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random
import shutil

from .budget import count_tokens, tokenizer_fingerprint
from .cli import read_json, write_json
from .config import Config
from .evidence import compact_config
from .full_demo import answer_metrics, normalized
from .model_cache import ModelCache, SemanticEncoder
from .reader import is_refusal, read_evidence
from .retrieval import Retriever, build_context
from .store import Store
from .usage_data import DATA, ORDERS, digest


GRAPHS = ('automatic', 'annotated')
METHODS = ('vector', 'static', 'dynamic', 'shuffled', 'frequency')
PROTOCOL = dict(support_orders=ORDERS, direct_candidates=6, seeds=2, max_selected_nodes=3,
                budget_tokens=128, budget_bytes=16000, shuffle_attempts=150,
                answer_methods=['static', 'dynamic'], answer_order=0,
                primary='source_recall', secondary='complete', splits=['dev','test'])


def chinese_refusal(answer):
    return normalized(answer) in {'未知','不详'} or is_refusal(answer)


def rewired(edges, seed, attempts):
    original = {(e['node_lo'], e['node_hi']):e['weight'] for e in edges}
    current = original.copy()
    best = current.copy()
    rng = Random(seed)
    accepted = 0
    for _ in range(attempts if len(current) >= 2 else 0):
        (a,b), (c,d) = rng.sample(sorted(current), 2)
        if len({a,b,c,d}) != 4:
            continue
        if rng.randrange(2):
            c,d = d,c
        p,q = tuple(sorted((a,c))), tuple(sorted((b,d)))
        if p in current or q in current:
            continue
        current[p], current[q] = current.pop((a,b)), current.pop(tuple(sorted((c,d))))
        accepted += 1
        if len(current.keys()-original.keys()) > len(best.keys()-original.keys()):
            best = current.copy()
    if (Counter(i for edge in original for i in edge) != Counter(i for edge in best for i in edge)
            or sorted(original.values()) != sorted(best.values())):
        raise AssertionError('Shuffle changed node degrees or effective weight distribution')
    output = [dict(node_lo=a, node_hi=b, weight=w) for (a,b),w in sorted(best.items())]
    return output, dict(attempts=attempts if len(original)>=2 else 0, swaps=accepted,
                        edges=len(original), changed=len(best.keys()-original.keys()))


class FrozenEdges:
    def __init__(self, store, run_id, edges):
        self.store, self.run_id, self.edges = store, run_id, edges

    def __getattr__(self, name):
        return getattr(self.store, name)

    def list_usage_edges(self, run_id, effective=True):
        if run_id != self.run_id or not effective:
            raise ValueError('A shuffled snapshot only exposes its frozen effective weights')
        return self.edges


def frequency_context(static, counts, cfg, notes, sources):
    maximum = max(counts.values(), default=0)
    ranked = []
    for row in static['ranked']:
        popularity = counts.get(row['memory_id'], 0) / maximum if maximum else 0
        ranked.append(dict(row, score=row['score'] + cfg.beta_usage * popularity, popularity=popularity))
    ranked.sort(key=lambda row: (-row['score'], row['memory_id']))
    selected, ids, context = [], [], ''
    for row in ranked:
        proposed = selected + [notes[row['memory_id']]]
        candidate, included = build_context(proposed, sources, layout=cfg.evidence_layout)
        if (len(candidate.encode()) > cfg.budget_bytes
                or count_tokens(candidate, cfg.tokenizer_sha256) > cfg.budget_tokens):
            continue
        selected, ids, context = proposed, included, candidate
        if len(selected) == cfg.max_selected_nodes:
            break
    return dict(context=context, selected_ids=[n['memory_id'] for n in selected], source_ids=ids,
                context_tokens=count_tokens(context,cfg.tokenizer_sha256), seeds=static['seeds'],
                candidate_ids=static['candidate_ids'], ranked=ranked)


def train(store, encoder, cfg, supports):
    traces = {}
    for ns, queries in supports.items():
        for index, order in enumerate(ORDERS):
            rid = f'{ns}-{index}-'
            engine = Retriever(store, encoder, cfg)
            for mode in METHODS[:3]:
                store.create_run(rid + mode, ns, mode, cfg.to_dict())
            first = queries[order[0]]
            static = engine.retrieve(rid+'static', first)
            dynamic = engine.retrieve(rid+'dynamic', first)
            if (static['ranked'], static['context']) != (dynamic['ranked'], dynamic['context']):
                raise AssertionError(f'Zero-history disagreement {rid}')
            events = []
            for pos in order:
                selections = {}
                for mode in METHODS[:3]:
                    result = engine.retrieve(rid+mode, queries[pos])
                    event = store.record_event(rid+mode, dict(result, phase='support', event_id=f's{pos}'))
                    selections[mode] = event['selected_ids']
                events.append(dict(question=queries[pos], selected=selections))
            edges = store.list_usage_edges(rid+'dynamic')
            shuffled, shuffle = rewired(edges, rid+'swap-v1', PROTOCOL['shuffle_attempts'])
            traces[rid] = dict(events=events, edges=edges, shuffled=shuffled, shuffle=shuffle,
                               zero_history_parity=True)
    return traces


def evaluate(store, encoder, cfg, traces, labels, graph):
    rows = []
    for ns, scenario in labels.items():
        notes = {r['memory_id']:r for r in store.list_nodes(ns)}
        sources = {r['interaction_id']:r for r in store.list_raw(ns)}
        for index in range(len(ORDERS)):
            rid = f'{ns}-{index}-'
            run_ids = [rid+mode for mode in METHODS[:3]]
            original = [store.state_hash(ns,k) for k in run_ids]
            trace = traces[rid]
            counts = Counter(n for e in trace['events'] for n in e['selected']['dynamic'])
            shuffle = FrozenEdges(store, rid+'dynamic', trace['shuffled'])
            engine = Retriever(store, encoder, cfg)
            for gold in scenario['questions']:
                q = gold['question']
                results = {m:engine.retrieve(rid+m, q) for m in METHODS[:3]}
                empty_freq = frequency_context(results['static'], {}, cfg, notes, sources)
                if empty_freq['selected_ids'] != results['static']['selected_ids'] or empty_freq['context'] != results['static']['context']:
                    raise AssertionError('Empty popularity must exactly reproduce static packing')
                results['shuffled'] = Retriever(shuffle, encoder, cfg).retrieve(rid+'dynamic', q)
                results['frequency'] = frequency_context(results['static'], counts, cfg, notes, sources)
                for method, result in results.items():
                    if (len(result['selected_ids']) > cfg.max_selected_nodes or result['context_tokens'] > cfg.budget_tokens
                            or len(result['context'].encode()) > cfg.budget_bytes):
                        raise AssertionError('Budget violation')
                    targets = set(gold['evidence'])
                    found = targets & set(result['source_ids'])
                    fields = {k:result[k] for k in ('source_ids','selected_ids','context','context_tokens','candidate_ids','seeds','ranked')}
                    rows.append(dict(graph=graph, scenario=ns, order=index, method=method, id=gold['id'],
                                     split=scenario['split'], condition=scenario['condition'], question=q,
                                     gold_sources=gold['evidence'], reference=gold['answer'],
                                     source_recall=len(found)/len(targets), complete=int(found==targets), **fields))
            if original != [store.state_hash(ns,k) for k in run_ids]:
                raise AssertionError(f'Evaluation mutated a graph {rid}')
            trace['frozen_verified'] = True
    return rows


def run(build, out, data):
    meta = read_json(build / 'build.json')
    if any(digest(data/name) != h for name,h in meta['inputs'].items()):
        raise ValueError('Scenario inputs differ from the frozen construction')
    if any(digest(build/(g+'.sqlite')) != meta['snapshots'][g] for g in GRAPHS):
        raise ValueError('Invalid snapshot digest')
    out.mkdir(parents=True, exist_ok=False)
    cache = ModelCache()
    if meta['models'] != cache.digests:
        raise ValueError('Local model digests differ from construction')
    encoder = SemanticEncoder(cache)
    cfg = replace(compact_config(Config(encoder_id=encoder.model_id, embedding_digest=cache.digests[encoder.model_id],
                  budget_tokens=PROTOCOL['budget_tokens'], budget_bytes=PROTOCOL['budget_bytes'],
                  tokenizer_sha256=tokenizer_fingerprint())), direct_k=PROTOCOL['direct_candidates'],
                  seed_k=PROTOCOL['seeds'], max_selected_nodes=PROTOCOL['max_selected_nodes'])
    write_json(out/'protocol.json', dict(protocol=PROTOCOL, configuration=cfg.to_dict(), build=digest(build/'build.json'),
               code={n:digest(Path(__file__).with_name(n)) for n in
                     ('usage_study.py','usage_data.py','retrieval.py','evidence.py','store.py','formation.py','reader.py')}))
    traces, rows = {}, []
    for g in GRAPHS:
        path = out / (g+'.sqlite')
        shutil.copyfile(build/(g+'.sqlite'),path)
        with Store(path) as store:
            traces[g] = train(store,encoder,cfg,read_json(data/'supports.json'))
        print(g, 'support complete', flush=True)
    labels = read_json(data/'labels.json')
    for g in GRAPHS:
        with Store(out/(g+'.sqlite')) as store:
            rows.extend(evaluate(store,encoder,cfg,traces[g],labels,g))
        print(g, 'retrieval complete', flush=True)
    write_json(out/'supports.json', traces)
    write_json(out/'retrieval.json', rows)
    for row in rows:
        if row['order']==PROTOCOL['answer_order'] and row['method'] in PROTOCOL['answer_methods']:
            prediction,_ = read_evidence(cache, row, row['question'])
            row.update(prediction=prediction, **answer_metrics(prediction['answer'],[row['reference']]),
                       refusal=chinese_refusal(prediction['answer']))
    # Full rankings are stored separately; summaries and QA stay easy to read.
    brief = [{k:v for k,v in row.items() if k not in ('ranked','seeds','candidate_ids')} for row in rows]
    write_json(out/'questions.json', brief)
    write_json(out/'calls.json', cache.log)
    print(f'{len(rows)} retrievals, {sum("prediction" in r for r in brief)} scored answers', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=DATA)
    args=parser.parse_args()
    run(args.build,args.output,args.data)
