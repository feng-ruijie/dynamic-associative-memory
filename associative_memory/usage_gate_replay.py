"""Retrospective routing between the frozen static and dynamic retrieval outputs."""
import argparse
from pathlib import Path
from statistics import mean

from .cli import read_json, write_json
from .model_cache import EMBED_MODEL, ModelCache, ROOT, SemanticEncoder
from .usage_data import DATA, digest
from .usage_report import metrics


THRESHOLDS = tuple(i / 100 for i in range(30, 91, 5))


class OfflineEmbeddingCache(ModelCache):
    """Use the original cache keys and normalization, with an inference cap of zero."""
    def __init__(self, embedding_digest):
        self.root = ROOT / '.local/model_cache'
        self.digests = {EMBED_MODEL: embedding_digest}
        self.max_calls = 0
        self.log = []


def use_history(trial, threshold):
    return threshold is not None and trial['similarity'] >= threshold


def summarize(trials, dynamic_enabled):
    outcomes = [t['dynamic'] if dynamic_enabled(t) else t['static'] for t in trials]
    deltas = [r['source_recall'] - t['static']['source_recall'] for r, t in zip(outcomes, trials)]
    return dict(**metrics(outcomes), uses_history=sum(dynamic_enabled(t) for t in trials),
                better=sum(d > 0 for d in deltas), worse=sum(d < 0 for d in deltas),
                delta_points=100 * mean(deltas))


def collect(questions, supports, encoder, split):
    trials = []
    for (namespace, question_id, order), baseline in questions.items():
        if baseline['static']['split'] != split:
            continue
        alternatives = baseline['dynamic'], baseline['static']
        question = baseline['static']['question']
        if any(r['question'] != question for r in alternatives):
            raise ValueError('Unpaired questions')
        history = supports[namespace]
        qvec = encoder.encode(question)
        similarity = max(float(qvec @ encoder.encode(earlier)) for earlier in history)
        trials.append(dict(id=question_id, namespace=namespace, order=order, similarity=similarity,
                           condition=baseline['static']['condition'], **baseline))
    return trials


def replay(run, data, output):
    files = read_json(run/'summary.json')['files']
    build = read_json(run.parent/'build.json')
    if (digest(run/'questions.json') != files['questions.json']
            or digest(data/'supports.json') != build['inputs']['supports.json']):
        raise ValueError('Question outputs or history differ from the original experiment')
    config = read_json(run/'protocol.json')['configuration']
    cache = OfflineEmbeddingCache(config['embedding_digest'])
    encoder = SemanticEncoder(cache)
    supports = read_json(data/'supports.json')
    questions = {}
    for r in read_json(run/'questions.json'):
        if r['graph']=='automatic' and r['method'] in ('static','dynamic'):
            questions.setdefault((r['scenario'],r['id'],r['order']),{})[r['method']] = r

    dev = collect(questions, supports, encoder, 'dev')
    grid = [{'threshold': t, **summarize(dev, lambda row: use_history(row, t))}
            for t in (*THRESHOLDS, None)]
    # Prefer the simpler rule when recall and full-evidence coverage are tied.
    best = max(grid, key=lambda r: (r['recall'], r['complete'], -r['uses_history'],
                                    1 if r['threshold'] is None else r['threshold']))
    selected = best['threshold']

    test = collect(questions, supports, encoder, 'test')
    grouped = {name: [t for t in test if t['condition']==name]
               for name in ('continuity','shift','distraction')}
    report = dict(retrospective=True, new_model_requests=0, cached_vectors=len(cache.log),
                  inputs=dict(questions_sha256=files['questions.json'], supports_sha256=build['inputs']['supports.json']),
                  rule='Use dynamic retrieval when the maximum question-to-history cosine is at least the threshold.',
                  selected_threshold=selected, development_grid=grid, development_selected=best)
    for split, subset in [('dev',dev), ('test',test), *grouped.items()]:
        report[split] = dict(static=summarize(subset, lambda _:False),
                             dynamic=summarize(subset, lambda _:True),
                             gated=summarize(subset, lambda t:use_history(t, selected)))
    report['test_cases'] = [dict(id=t['id'], order=t['order'], condition=t['condition'], similarity=t['similarity'],
                                 question=t['static']['question'], dynamic_enabled=use_history(t, selected),
                                 static_sources=t['static']['source_ids'], dynamic_sources=t['dynamic']['source_ids'],
                                 delta=t['dynamic']['source_recall']-t['static']['source_recall']) for t in test]
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,report)
    print(f'Threshold: {selected}')
    for split in ('dev','test','continuity','shift','distraction'):
        block = report[split]
        print(split, *(f'{m}: {v["recall"]:.2f} ({v["delta_points"]:+.2f} pp, {v["uses_history"]} active)'
                       for m,v in block.items()))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/usage_final/paired')
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    replay(args.run,args.data,args.output)
