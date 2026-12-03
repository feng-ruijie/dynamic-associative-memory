"""Check the signed context effect on the third dialogue before inspecting its answer scores."""
import argparse
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from .budget import count_tokens
from .cli import read_json, write_json
from .evidence import source_context
from .model_cache import ModelCache, ROOT
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer
from .seeded_budget_trial import SEEDS, check_reply, payload
from .store import Store
from .usage_data import digest


ARMS = ('generated','frequency_filtered')
ORDER_SEED = 2026120119


def prepare(run, graph):
    report = read_json(graph)
    public = read_json(run/'protocol.json')
    qa = read_json(SOURCE)[public['sample_index']]['qa']
    snapshot = run/'our_build.sqlite'
    original = digest(snapshot)
    preview = read_json(run.parent/'content_link_screen_conv42/retrieval_preview.json')
    if (public['namespace']!='conv-42' or digest(SOURCE)!=public['source_sha256']
            or original!=read_json(run/'our_build.json')['snapshot_sha256']
            or original!=preview['snapshot_sha256']):
        raise ValueError('The third-dialogue snapshot or corpus changed')
    cases = report['dialogues'][public['namespace']]['cases']
    expected = [i for i in public['questions'] if qa[i]['category']!=5]
    if len(cases)!=32 or [int(r['id'][1:]) for r in cases]!=expected:
        raise ValueError('The graph experiment does not cover the registered answerable questions')
    reference = {r['index']:r for r in preview['rows']}
    fingerprint = public['our_configuration']['tokenizer_sha256']
    ready = {}
    with Store(snapshot) as source:
        raw = {r['interaction_id']:r for r in source.list_raw(public['namespace'])}
        for i,row in zip(expected,cases):
            if qa[i]['question']!=row['question'] or row['arms']['generated']['context_hash']!=reference[i]['full']['hash']:
                raise ValueError('Original graph context differs from the earlier offline preview')
            contexts = {}
            for arm in ARMS:
                archived = row['arms'][arm]
                ctx,ids = source_context([dict(source_ids=archived['sources'])],raw)
                if (ids!=archived['sources'] or sha256(ctx.encode()).hexdigest()!=archived['context_hash']
                        or count_tokens(ctx,fingerprint)!=archived['tokens']):
                    raise ValueError('The packed context did not reproduce')
                contexts[arm]=ctx,ids
            if contexts[ARMS[0]][0]!=contexts[ARMS[1]][0]:
                ready[i]=contexts
    if not ready or digest(snapshot)!=original:
        raise ValueError('Empty changed-context sample or modified frozen memory')
    return public,qa,expected,ready


def test(run, graph, out):
    public,qa,all_indices,changed = prepare(run,graph)
    note = dict(code_sha256=digest(Path(__file__)),graph_trial_sha256=digest(graph),
                benchmark_sha256=digest(run/'protocol.json'),namespace=public['namespace'],
                questions=all_indices,changed_questions=sorted(changed),arms=list(ARMS),seeds=list(SEEDS),
                temperature=public['answer_temperature'],order_seed=ORDER_SEED,
                hypothesis='The direction of the answer difference from frequency-filtered links replicates '
                           'on the third dialogue at the same two decoder seeds.',
                primary='Mean paired F1 difference over all 32 questions. Identical context and seed pairs '
                        'contribute a structural zero and need no generator call.',
                scope='The 10-percent frequency threshold was fixed before answer generation. '
                      'The retrieval outcomes have already been observed.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=note:
        raise ValueError('The answer confirmation protocol changed')
    if not protocol.exists():
        if (run/'scores.json').exists():
            raise ValueError('The main answer scores were already available before confirmation registration')
        write_json(protocol,note)
    cache = ModelCache(max_calls=len(changed)*len(SEEDS)*len(ARMS),context_length=public['server_context'])
    if cache.digests!=public['models']:
        raise ValueError('The local models differ from the registered comparison')
    fingerprint = public['our_configuration']['tokenizer_sha256']
    rng = Random(ORDER_SEED)
    observations = []
    for i,contexts in changed.items():
        question = qa[i]['question']
        for seed in SEEDS:
            order = list(ARMS)
            rng.shuffle(order)
            row = dict(index=i,seed=seed,question=question,order=order,answers={})
            for arm in order:
                context,ids = contexts[arm]
                request = payload(cache,context,question,ids,note['temperature'],2048,seed,fingerprint)
                key = dict(backend='ollama_seeded_chat',request=request,model_digest=cache.digests[cache.client.model])
                reply = cache.request('entity_frequency_confirmation',key,lambda:cache.client._request('/api/chat',request))
                value = check_reply(cache,reply,ids)
                row['answers'][arm] = dict(answer=value['answer'],citations=value['source_ids'],
                                          receipt=cache.log[-1]['key'],input_tokens=reply['prompt_eval_count'])
            observations.append(row)
        print(f'q{i:04}: two seeds complete',flush=True)
    qa_class,score = author_scorer()
    by_index = {i:{str(s):0.0 for s in SEEDS} for i in all_indices}
    for row in observations:
        q = qa[row['index']]
        label = qa_class(question=q['question'],answer=q['answer'],category=q['category'],evidence=q['evidence'])
        for a in row['answers'].values():
            a['f1'] = score(a['answer'],label,False)[1]['f1']
        by_index[row['index']][str(row['seed'])] = row['answers'][ARMS[1]]['f1']-row['answers'][ARMS[0]]['f1']
    rng = np.random.default_rng(42)
    strata = [np.array([mean(by_index[i].values()) for i in all_indices if qa[i]['category']==c]) for c in (1,2,3,4)]
    samples = sum(rng.choice(s,(10000,len(s)),replace=True).sum(axis=1) for s in strata)/len(all_indices)
    seeded = {key:100*mean(vals[key] for vals in by_index.values()) for key in (str(x) for x in SEEDS)}
    summary = dict(all_questions=len(all_indices),changed=len(changed),by_seed_delta_points=seeded,
                   paired_delta_points=mean(seeded.values()),
                   conditional_question_interval=[100*float(x) for x in np.quantile(samples,[.025,.975])])
    write_json(out/'scores.json',dict(protocol=note,summary=summary,per_question_deltas=by_index,
                                     cases=observations,calls=cache.log,cloud_calls=0))
    print(summary,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'runs/official_replication_42')
    p.add_argument('--graph',type=Path,default=ROOT/'runs/entity_frequency_graph_trial/recall.json')
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    test(args.run,args.graph,args.output)
