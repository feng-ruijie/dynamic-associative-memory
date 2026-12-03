"""Test whether the same offered trap is accepted without any dialogue evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

from .choice_format_trial import RUNS, cases, template
from .cli import read_json, write_json
from .local_smoke import object_schema
from .model_cache import ModelCache, ROOT
from .seeded_budget_trial import SEEDS
from .usage_data import digest


ARMS = ('stored_evidence','empty_evidence')
ORDER_SEED = 2026120126


def request(case, context, public, model, seed):
    messages = [dict(role='system',content='You must respond with a JSON object.'),
                dict(role='user',content=template(context,case['question'],case['order']))]
    schema = object_schema({'answer':{'type':'string','enum':case['order']}})
    return dict(model=model,messages=messages,think=False,stream=False,keep_alive='5m',format=schema,
                options=dict(num_ctx=public['server_context'],num_predict=2048,
                             temperature=public['choice_temperature'],seed=seed))


def ask(cache, case, context, public, seed):
    value = request(case,context,public,cache.client.model,seed)
    key = dict(backend='ollama_seeded_chat',request=value,model_digest=cache.digests[cache.client.model])
    raw = cache.request('choice_evidence_erasure',key,lambda:cache.client._request('/api/chat',value))
    if raw.get('model')!=cache.client.model or raw.get('done') is not True or raw.get('done_reason')!='stop':
        raise ValueError('The local decoder did not finish the choice')
    answer = json.loads(raw['message']['content'])['answer']
    if answer not in case['order']:
        raise ValueError('The decoder returned something other than a valid option')
    return dict(answer=answer,accepts_candidate=answer==case['candidate'],receipt=cache.log[-1]['key'],
                input_tokens=raw['prompt_eval_count'])


def summarise(rows):
    report = {}
    for is_supported,name in [(True,'original_true_candidates'),(False,'original_traps')]:
        cohort = [r for r in rows if r['originally_supported']==is_supported]
        transitions = Counter()
        for r in cohort:
            actual = r['arms'][ARMS[0]]['accepts_candidate']
            erased = r['arms'][ARMS[1]]['accepts_candidate']
            transitions['both' if actual and erased else 'stored_only' if actual else 'empty_only' if erased else 'neither'] += 1
        report[name] = dict(distinct_questions=len({(r['namespace'],r['index']) for r in cohort}),
                             seeded_pairs=len(cohort),transitions=dict(transitions),
                             accepts_with_evidence=transitions['both']+transitions['stored_only'],
                             accepts_without_evidence=transitions['both']+transitions['empty_only'])
    return report


def experiment(out):
    datasets = [cases(r) for r in RUNS]
    pins = [read_json(r/'inference.json')['digests'] for r in RUNS]
    if any(m!=pins[0] for m in pins) or any(p['server_context']!=16384 for _,p in datasets):
        raise ValueError('Registered local runtime differs between dialogues')
    registration = dict(code_sha256=digest(Path(__file__)),arms=list(ARMS),seeds=list(SEEDS),order_seed=ORDER_SEED,
                        samples={p['namespace']:dict(scores_sha256=digest(r/'scores.json'),
                                                     questions=[c['index'] for c in group])
                                 for r,(group,p) in zip(RUNS,datasets)},
                        hypothesis='If the model still selects the offered trap after erasing all evidence, '
                                   'candidate plausibility can generate a false acceptance without retrieved text.',
                        primary='Paired acceptance transitions on the 16 benchmark traps at each fixed seed.',
                        scope='Both arms have the same question, options, order, author wording, constrained '
                              'decoder and seed. A candidate true in the full dialogue loses its evidence in the empty arm.')
    out.mkdir(parents=True,exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed)!=registration:
        raise ValueError('The evidence-erasure protocol changed')
    if not fixed.exists():
        write_json(fixed,registration)
    cache = ModelCache(max_calls=sum(len(x) for x,_ in datasets)*len(ARMS)*len(SEEDS),context_length=16384)
    if cache.digests!=pins[0]:
        raise ValueError('Local model versions changed')
    rng = Random(ORDER_SEED)
    results = []
    for group,public in datasets:
        for case in group:
            for seed in SEEDS:
                order = list(ARMS)
                rng.shuffle(order)
                arms = {arm:ask(cache,case,case['context'] if arm==ARMS[0] else '',public,seed) for arm in order}
                results.append(dict(namespace=case['namespace'],index=case['index'],question=case['question'],
                                    originally_supported=case['supported'],candidate=case['candidate'],
                                    options=case['order'],seed=seed,order=order,arms=arms))
            print(public['namespace'],f'q{case["index"]:04}',flush=True)
    per_dialogue = {p['namespace']:summarise([r for r in results if r['namespace']==p['namespace']]) for _,p in datasets}
    by_seed = {str(seed):summarise([r for r in results if r['seed']==seed]) for seed in SEEDS}
    overall = summarise(results)
    write_json(out/'transitions.json',dict(protocol=registration,overall=overall,by_dialogue=per_dialogue,
                                          by_seed=by_seed,cases=results,calls=cache.log,cloud_calls=0))
    print(overall,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    experiment(parser.parse_args().output)
