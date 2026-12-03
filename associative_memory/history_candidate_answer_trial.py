"""Score frozen candidate-selection contexts with the same local answer reader."""
import argparse
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

from .budget import count_tokens, tokenizer_fingerprint
from .cli import read_json, write_json
from .evidence import source_context
from .history_candidate_reader_trial import ARMS as EXPANSION_ARMS
from .model_cache import ModelCache, ROOT
from .official_pilot_report import author_scorer
from .public_usage_replay import fixtures
from .reader import SHORT_READER, is_refusal, read_evidence
from .store import Store
from .usage_data import digest


ARMS = ('original', *EXPANSION_ARMS)
ORDER_SEED = 2026120158
CONTEXT_LENGTH = 4096
BUDGET = 2000


def prepare(root):
    selection = root / 'history_candidate_reader/recall.json'
    protocol = root / 'history_candidate_reader/protocol.json'
    prior = root / 'public_verified_feedback/recall.json'
    contexts = read_json(selection)
    feedback = read_json(prior)
    if (contexts['protocol'] != read_json(protocol) or contexts['cloud_calls'] != 0
            or contexts['protocol']['previous_sha256'][0] != digest(prior)):
        raise ValueError('Candidate-selection provenance changed')
    fingerprint = tokenizer_fingerprint()
    groups = {}
    model_digests = []
    snapshot_digests = {}
    for folder, public, qa, _, heldout in fixtures(root):
        ns = public['namespace']
        snapshot = folder / 'memory.sqlite'
        checksum = digest(snapshot)
        if checksum != feedback['protocol']['inputs'][ns]['snapshot_sha256']:
            raise ValueError('Original dialogue snapshot changed')
        model_digests.append(read_json(folder / 'inference.json')['digests'])
        snapshot_digests[ns] = checksum
        with Store(snapshot) as store:
            raw = {r['interaction_id']: r for r in store.list_raw(ns)}
        rows = contexts['results'][ns]['cases']
        previous = {r['index']: r for r in feedback['dialogues'][ns]['cases']}
        indices = [r['index'] for r in rows]
        if indices != contexts['protocol']['queries'][ns] or not set(indices) <= set(heldout):
            raise ValueError('Answer evaluation sample changed')
        groups[ns] = []
        for row in rows:
            index = row['index']
            label = qa[index]
            old = previous[index]
            if (label['question'] != row['question'] or label['category'] == 5
                    or row['original'] != old['static']['sources']
                    or row['gold'] != sorted(set(label.get('evidence') or []))):
                raise ValueError('Original context, question, or evidence label changed')
            source_lists = {'original': row['original']}
            source_lists.update({a: row['arms'][a]['selected'] for a in EXPANSION_ARMS})
            inputs = {}
            for arm, passages in source_lists.items():
                context, ids = source_context([{'source_ids': passages}], raw)
                tokens = count_tokens(context, fingerprint)
                if ids != passages or tokens > BUDGET:
                    raise ValueError('Evidence ordering or context budget changed')
                selection_tokens = 0 if arm == 'original' else row['arms'][arm]['selector_tokens']
                inputs[arm] = dict(context=context, source_ids=ids, context_tokens=tokens,
                                   selection_tokens=selection_tokens)
            if digest(snapshot) != checksum:
                raise ValueError('Reading evidence modified the original dialogue snapshot')
            groups[ns].append((index, label, inputs))
    if not model_digests or any(pin != model_digests[0] for pin in model_digests):
        raise ValueError('Expected the same pinned local models across dialogues')
    plan = dict(code_sha256=digest(Path(__file__)), selector_sha256=digest(selection),
                inputs=snapshot_digests, sample=contexts['protocol']['queries'],
                reader_prompt_sha256=sha256(SHORT_READER.encode()).hexdigest(), model_digests=model_digests[0],
                arms=list(ARMS), order_seed=ORDER_SEED, context_length=CONTEXT_LENGTH,
                evidence_budget=BUDGET, temperature=0, tokenizer=fingerprint,
                hypothesis='Related history improves answer F1 when source counts and evidence budgets match.',
                primary='Within-dialogue paired F1 against original, global, and random-history controls.',
                scope='All 16 previously inspected evidence-miss questions. One local decoder setting.')
    return plan, groups


def summarize(rows):
    arms = {a: dict(f1=100 * mean(r['arms'][a]['f1'] for r in rows),
                    refusals=sum(r['arms'][a]['refusal'] for r in rows),
                    mean_total_tokens=mean(r['arms'][a]['total_tokens'] for r in rows)) for a in ARMS}
    pairs = {}
    for control in ('original', 'global', 'random_history'):
        deltas = [r['arms']['related_history']['f1'] - r['arms'][control]['f1'] for r in rows]
        pairs[control] = dict(delta_points=100 * mean(deltas), wins=sum(d > 1e-12 for d in deltas),
                              ties=sum(abs(d) <= 1e-12 for d in deltas), losses=sum(d < -1e-12 for d in deltas))
    return dict(questions=len(rows), arms=arms, related_history_vs=pairs)


def experiment(root, out, prepare_only=False):
    plan, groups = prepare(root)
    out.mkdir(parents=True, exist_ok=True)
    protocol = out / 'protocol.json'
    if protocol.exists() and read_json(protocol) != plan:
        raise ValueError('The answer trial protocol changed')
    if not protocol.exists():
        write_json(protocol, plan)
    if prepare_only:
        print(plan['sample'], flush=True)
        return
    cache = ModelCache(max_calls=len(ARMS) * sum(map(len, groups.values())), context_length=CONTEXT_LENGTH)
    if cache.digests != plan['model_digests']:
        raise ValueError('The pinned local models changed')
    qa_class, score = author_scorer()
    rng = Random(ORDER_SEED)
    results = {}
    for ns, questions in groups.items():
        rows = []
        for index, label, contexts in questions:
            question = label['question']
            ref = qa_class(question=question, answer=label['answer'], category=label['category'],
                           evidence=label['evidence'])
            order = list(ARMS)
            rng.shuffle(order)
            arms = {}
            for arm in order:
                inputs = contexts[arm]
                value, response = read_evidence(cache, inputs, question)
                answer_tokens = response['prompt_eval_count'] + response['eval_count']
                arms[arm] = dict(answer=value['answer'], citations=value['source_ids'],
                                 f1=score(value['answer'], ref, False)[1]['f1'],
                                 refusal=is_refusal(value['answer']), sources=inputs['source_ids'],
                                 context_tokens=inputs['context_tokens'], selection_tokens=inputs['selection_tokens'],
                                 answer_tokens=answer_tokens, total_tokens=answer_tokens + inputs['selection_tokens'],
                                 receipt=cache.log[-1]['key'])
            rows.append(dict(index=index, question=question, category=label['category'], arms=arms))
            print(ns, f'q{index:04}: all four arms complete', flush=True)
        results[ns] = dict(summary=summarize(rows), cases=rows)
        print(ns, results[ns]['summary'], flush=True)
    write_json(out / 'scores.json', dict(protocol=plan, results=results, calls=cache.log, cloud_calls=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    experiment(args.runs, args.output, args.prepare_only)
