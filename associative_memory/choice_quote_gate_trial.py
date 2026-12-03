"""Check whether a separately grounded verifier reduces false choice acceptances."""
import argparse
import json
from pathlib import Path
import re
from statistics import mean

from .choice_evidence_erasure_trial import ask
from .choice_format_trial import RUNS, cases
from .choice_role_binding_trial import tallies
from .cli import read_json, write_json
from .local_smoke import object_schema, text
from .model_cache import ModelCache, ROOT
from .official_pilot_report import compact_ids
from .seeded_budget_trial import SEEDS
from .usage_data import digest


VERIFIER = (
    'Independently verify whether the dialogue excerpts support the proposed answer to the question. '
    'Identify the person, event and relationship that the question asks about, including time when specified. '
    'A match for another speaker, relation or event is insufficient, even when the candidate words are present. '
    'When all required details are supported, set supported to true and give one or two exact contiguous '
    'quotes from the relevant source lines, including the surrounding words that establish the claim. '
    'Give each source ID and its quote exactly as shown without ellipses or paraphrases. '
    'If the passages do not establish the proposed answer, set supported to false and return no quotes.'
)
ARMS = ('direct', 'verifier_judgment', 'quote_checked')


def register(out):
    runs = (*RUNS, ROOT / 'runs/official_replication_42')
    groups = [cases(run) for run in runs]
    models = [read_json(run / 'inference.json')['digests'] for run in runs]
    if any(m != models[0] for m in models) or any(p['server_context'] != 16384 for _, p in groups):
        raise ValueError('The dialogue runtime profiles differ')
    plan = dict(code_sha256=digest(Path(__file__)), seeds=list(SEEDS), models=models[0],
                inputs={p['namespace']: dict(scores_sha256=digest(run / 'scores.json'),
                                             indices=[r['index'] for r in rows])
                        for run, (rows, p) in zip(runs, groups)},
                arms=list(ARMS), verifier_prompt=VERIFIER, verifier_temperature=0,
                hypothesis='An independent support judgment with a checked literal quote reduces false '
                           'acceptances of mismatched people, relations and events.',
                primary='Reject more traps and retain all supported candidates accepted by matched direct choices.',
                secondary='Positive losses, additional tokens, and rejection due to quote validation alone.',
                scope='The 24 supported and 24 adversarial candidates already used across three public dialogues. '
                      'The same evidence and choice seeds are used. Prior benchmark output is not shown to the verifier.')
    out.mkdir(parents=True, exist_ok=True)
    protocol = out / 'protocol.json'
    if protocol.exists() and read_json(protocol) != plan:
        raise ValueError('The quote-gate trial protocol changed')
    if not protocol.exists():
        write_json(protocol, plan)
    return plan, groups


def normalize_quote(value):
    return ' '.join(value.casefold().split())


def verify(cache, case):
    context = case['context']
    ids = set(compact_ids(context))
    lines = {}
    for line in context.splitlines():
        match = re.match(r'^\[([^\]]+)\] (.*)$', line)
        if match and match[1] in ids:
            lines[match[1]] = normalize_quote(match[2])
    if not lines or set(lines) != ids:
        raise ValueError('Expected the original compact source lines')
    inputs = dict(question=case['question'], proposed_answer=case['candidate'])
    messages = [dict(role='system', content=VERIFIER),
                dict(role='user', content=context + '\n' + json.dumps(inputs, ensure_ascii=False))]
    quote = object_schema({'source_id': {'type': 'string', 'enum': sorted(ids)}, 'quote': text()})
    schema = object_schema({'supported': {'type': 'boolean'},
                            'quotes': {'type': 'array', 'items': quote, 'maxItems': 2}})
    response = cache.chat(messages, schema, 'choice_quote_verifier', 768)
    value = json.loads(response['message']['content'])
    if type(value['supported']) is not bool or not isinstance(value['quotes'], list) or len(value['quotes']) > 2:
        raise ValueError('Invalid verifier decision')
    checks = []
    for item in value['quotes']:
        quoted = normalize_quote(item['quote'])
        checks.append(len(quoted.split()) >= 4 and quoted in lines.get(item['source_id'], ''))
    return dict(judgment=value['supported'], passed_quote=bool(checks) and all(checks),
                quotes=value['quotes'], checks=checks, receipt=cache.log[-1]['key'],
                tokens=response['prompt_eval_count'] + response['eval_count'])


def summarize(rows):
    summary = {arm: tallies(rows, arm) for arm in ARMS}
    for arm in ARMS[1:]:
        summary[arm].update(positives_lost=sum(r['supported'] and r['direct'] and not r[arm] for r in rows),
                            extra_traps_rejected=sum(not r['supported'] and r['direct'] and not r[arm] for r in rows))
    summary['mean_added_tokens_per_choice'] = mean(r['verifier']['tokens'] if r['verifier'] else 0 for r in rows)
    return summary


def experiment(out):
    plan, groups = register(out)
    cache = ModelCache(max_calls=sum(len(group) for group, _ in groups) * (len(SEEDS) + 1), context_length=16384)
    if cache.digests != plan['models']:
        raise ValueError('The runtime no longer matches the fixed model digests')
    rows = []
    for group, public in groups:
        for case in group:
            controls = {seed: ask(cache, case, case['context'], public, seed) for seed in SEEDS}
            checked = verify(cache, case) if any(r['accepts_candidate'] for r in controls.values()) else None
            for seed, base in controls.items():
                accepted = base['accepts_candidate']
                judged = bool(accepted and checked and checked['judgment'])
                rows.append(dict(namespace=case['namespace'], index=case['index'], seed=seed,
                                 question=case['question'], candidate=case['candidate'], supported=case['supported'],
                                 direct=accepted, verifier_judgment=judged,
                                 quote_checked=bool(judged and checked['passed_quote']), baseline=base,
                                 verifier=checked if accepted else None))
        print(public['namespace'], summarize([r for r in rows if r['namespace'] == public['namespace']]), flush=True)
    all_rows = summarize(rows)
    by_dialogue = {p['namespace']: summarize([r for r in rows if r['namespace'] == p['namespace']])
                   for _, p in groups}
    write_json(out / 'scores.json', dict(protocol=plan, pooled=all_rows, by_dialogue=by_dialogue,
                                        cases=rows, calls=cache.log, cloud_calls=0))
    print('Pooled', all_rows, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    experiment(parser.parse_args().output)
