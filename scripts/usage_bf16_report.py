"""Score the locked crossover by scenario and check the actual token and stop logs."""
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from associative_memory.budget import count_tokens
from associative_memory.cli import read_json, write_json
from associative_memory.full_demo import answer_metrics
from associative_memory.usage_data import ORDERS, digest
if __package__:
    from . import usage_bf16_trial as trial
else:
    import usage_bf16_trial as trial


def lines(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def model_costs(out):
    totals, answers = {}, {}
    for phase, expected in [('retained_notes', 54), ('linking', 162), ('answer', None)]:
        batches = list(lines(out/(phase+'.jsonl')))
        rows = [r for b in batches for r in b['responses']]
        good = [r for r in rows if not r['error']]
        if expected and (len(good) != expected or len({r['key'] for r in good}) != expected):
            raise ValueError(f'{phase} incomplete')
        for r in good:
            if (r['finish'] != 'eos' or r['stop_id'] is None or r['output_tokens'] > r['limit']
                    or r['padded_input']+r['limit'] > trial.backend.WINDOW):
                raise ValueError('Unverified termination or context overflow')
            trial.backend.validate(phase, r['messages'][1]['content'], r['text'])
            if phase == 'answer':
                if r['messages'][0]['content'] != trial.PROMPT:
                    raise ValueError('Reader prompt changed')
                answers[r['messages'][1]['content']] = r['text']
        totals[phase] = dict(attempts=len(rows), accepted=len(good), batches=len(batches),
                             seconds=sum(b['seconds'] for b in batches),
                             input_tokens=sum(r['input_tokens'] for r in rows),
                             output_tokens=sum(r['output_tokens'] for r in rows),
                             max_input=max(r['input_tokens'] for r in rows),
                             max_output=max(r['output_tokens'] for r in rows),
                             length_stops=sum(r['finish']=='length' for r in rows),
                             errors=dict(Counter(r['error'] for r in rows if r['error'])))
    for phase in ('documents', 'queries'):
        batches = list(lines(out/(phase+'.jsonl')))
        tokens = [t for b in batches for t in b['input_tokens']]
        totals[phase] = dict(texts=len(tokens), batches=len(batches), input_tokens=sum(tokens),
                             output_tokens=0, max_input=max(tokens), seconds=sum(b['seconds'] for b in batches))
    return totals, answers


def audit(out, cfg, prior, tests, answers):
    rows = read_json(out/'decisions.json')
    result = {(r['run'],r['topic'],r['arm']): r for r in rows}
    expected = {f'{ns}-{h}-{o}-{b}' for ns,h,o,b in product(tests,trial.SUPPORT,range(len(ORDERS)),trial.BUDGETS)}
    if len(result) != len(rows) or set(result) != set(product(expected,trial.SUPPORT,trial.ARMS)):
        raise ValueError('Missing or duplicate decision')
    token_checks = defaultdict(Counter)
    @lru_cache(maxsize=None)
    def tokens(text):
        return count_tokens(text, cfg.tokenizer_sha256)

    def check(item, budget, kind):
        c = token_checks[f'{kind}_{budget}']
        used = tokens(item['context'])
        if used != item['context_tokens'] or used > budget or len(item['context'].encode()) > cfg.budget_bytes:
            raise ValueError('Inconsistent token or byte count')
        c['count'] += 1
        c['max_tokens'] = max(used, c['max_tokens'])
        c['total_tokens'] += used
        c['fewer_than_three'] += int(len(item['selected_ids']) < 3)
        c['token_rejections'] += sum(s['reason']=='token_budget' for s in item['skipped'])
        c['byte_rejections'] += sum(s['reason']=='byte_budget' for s in item['skipped'])

    traces = {}
    for t in lines(out/'supports.jsonl'):
        rid = t['run']
        ns, history, order, b = rid.rsplit('-', 3)
        if rid in traces or [e['query'] for e in t['events']] != [prior[ns][history][i] for i in ORDERS[int(order)]]:
            raise ValueError('Support mismatch')
        for i, e in enumerate(t['events']):
            check(e, int(b), 'support')
            if e['pre_step'] != i:
                raise ValueError('Wrong support timestamp')
        traces[rid] = t
    if set(traces) != expected:
        raise ValueError('Missing histories')
    visited = set()
    for item in lines(out/'retrieval.jsonl'):
        key = item['run'], item['topic'], item['arm']
        r, raw = result[key], item['result']
        spec = tests[r['scenario']][r['topic']]
        if (key in visited or raw['query'] != spec['question'] or raw['context'] != r['context']
                or raw['source_ids'] != r['sources'] or raw['context_tokens'] != r['tokens']
                or r['matched'] != (r['history'] == r['topic'])):
            raise ValueError('Retrieval records disagree')
        check(raw, r['budget'], 'query')
        r.update(**spec, hits=len(set(spec['gold']).intersection(r['sources'])))
        visited.add(key)
    if visited != set(result):
        raise ValueError('Missing retrievals')
    seen = set()
    for ans in read_json(out/'answers.json'):
        key = ans['run'], ans['topic'], ans['arm']
        r = result[key]
        prompt = '记录：\n'+r['context']+'\n问题：'+r['question']
        if (key in seen or r['order'] or r['budget'] != 128 or r['arm'] not in trial.ARMS[:4]
                or answers[prompt] != ans['prediction']):
            raise ValueError('Unpaired answer')
        scores = answer_metrics(ans['prediction'], [r['reference']])
        if any(ans[k] != v for k,v in scores.items()):
            raise ValueError('Answer rescore mismatch')
        r.update(prediction=ans['prediction'], **scores)
        seen.add(key)
    if len(seen) != 288:
        raise ValueError('Missing answers')
    base = [r for r in rows if r['budget']==128]
    changes = sum(r['context'] != result[r['run'][:-3]+'512',r['topic'],r['arm']]['context'] for r in base)
    histories = [t for rid,t in traces.items() if rid.endswith('-128')]
    support_changes = sum(e['selected_ids'] != other['selected_ids'] for t in histories
                          for e,other in zip(t['events'],traces[t['run'][:-3]+'512']['events'],strict=True))
    for ns,topic,arm in product(tests,trial.SUPPORT,['static','static_plus']):
        if len({r['context'] for r in base if (r['scenario'],r['topic'],r['arm'])==(ns,topic,arm)}) != 1:
            raise ValueError('History leaked into static control')
    checks = dict(tokens=dict(token_checks), query_context_changes_128_to_512=changes,
                  support_selection_changes_128_to_512=support_changes, histories_128=len(histories),
                  support_retrieval_and_update_seconds_128=sum(t['support_seconds'] for t in histories),
                  usage_edges_128=sum(len(t['edges']) for t in histories),
                  unchanged_shuffles_128=sum(t['audit']['changed']==0 for t in histories))
    return rows, checks


def bootstrap(rows, deltas):
    by_scene = defaultdict(list)
    for r,d in zip(rows,deltas,strict=True):
        by_scene[r['group'],r['scenario']].append(d)
    rng = np.random.default_rng(42)
    draws = np.zeros(10000)
    for group in sorted({g for g,ns in by_scene}):
        values = [mean(v) for (g,ns),v in sorted(by_scene.items()) if g==group]
        draws += rng.choice(values,(10000,len(values))).sum(axis=1)
    return np.quantile(draws*100/len(by_scene), [.025,.975]).tolist()


def contrast(rows, control):
    deltas = [(x['hits']-y['hits'])/3 for x,y in zip(rows,control,strict=True)]
    return dict(delta_pp=100*mean(deltas), scene_interval_pp=bootstrap(rows,deltas),
                better=sum(d>0 for d in deltas), tied=deltas.count(0), worse=sum(d<0 for d in deltas))


def table(subset):
    arms = {m:[r for r in subset if r['arm']==m] for m in trial.ARMS}
    table = {}
    for name,rows in arms.items():
        answered = [r for r in rows if 'prediction' in r]
        reasons = dict(answers=len(answered), exact_pct=100*mean(r['exact_match'] for r in answered),
                       char_f1=100*mean(r['char_f1'] for r in answered),
                       unknown=sum(r['prediction'].strip('。')=='未知' for r in answered)) if answered else None
        table[name] = dict(recall_pct=100*mean(r['hits']/3 for r in rows),
                           complete_pct=100*mean(r['hits']==3 for r in rows), n=len(rows),
                           tokens=mean(r['tokens'] for r in rows), vs_static=contrast(rows, arms['static']),
                           reader_order0=reasons)
    return table


def report(out):
    cfg = trial.register(out)
    prior, tests = trial.inputs(out)
    costs, answers = model_costs(out)
    rows, audit_info = audit(out, cfg, prior, tests, answers)
    primary = [r for r in rows if r['budget']==128]
    tables = dict(balanced=table(primary), wide=table([r for r in rows if r['budget']==512]))
    for matched, label in [(True,'matched'),(False,'opposite')]:
        subset = [r for r in primary if r['matched']==matched]
        tables[label] = table(subset)
        for group in ('near', 'distinct'):
            tables[label+'_'+group] = table([r for r in subset if r['group']==group])
    contrasts, changes = {}, []
    pairs = {(r['scenario'],r['topic'],r['order'],r['matched'],r['arm']):r for r in primary}
    for name in ('dynamic','gated'):
        rows_arm = [r for r in primary if r['arm']==name]
        matched = [r for r in rows_arm if r['matched']]
        opposite = [pairs[r['scenario'],r['topic'],r['order'],False,name] for r in matched]
        contrasts[name] = dict(matched_vs_opposite=contrast(matched,opposite))
        for control in ('static_plus','shuffled' if name=='dynamic' else 'shuffled_gated'):
            controls = [pairs[r['scenario'],r['topic'],r['order'],r['matched'],control] for r in rows_arm]
            contrasts[name]['vs_'+control] = contrast(rows_arm,controls)
        for r in rows_arm:
            s = pairs[r['scenario'],r['topic'],r['order'],r['matched'],'static']
            if r['sources'] != s['sources']:
                changes.append(dict(**r, static_sources=s['sources'], static_context=s['context'],
                                    static_prediction=s.get('prediction'), delta_hits=r['hits']-s['hits']))
    write_json(out/'changes.json', changes)
    write_json(out/'scored.json', rows)
    summary = dict(status='complete', recorded=datetime.now().astimezone().isoformat(),
                   protocol=read_json(out/'protocol.json'), build=read_json(out/'build.json'),
                   model_costs=costs, audit=audit_info, tables=tables, contrasts=contrasts,
                   units='Evidence recall and completeness in %. Counts repeat 36 questions across histories and '
                         'orders. Balanced averages both histories equally. 95% percentile intervals by scene. '
                         'Reader outputs reused across identical prompts; exact and character F1 on 0-100 scale. '
                         'Token counts exclude input padding and include generated terminator. Embeddings separate.')
    write_json(out/'summary.json', summary)
    for label in ('balanced','matched','opposite'):
        print(label, {k:round(v['recall_pct'],3) for k,v in tables[label].items()})
    print(audit_info, contrasts)


if __name__=='__main__':
    report(Path(sys.argv[1]))
