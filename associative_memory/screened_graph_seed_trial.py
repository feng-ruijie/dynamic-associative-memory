"""Check fixed-seed answer differences for the confirmed half-link screening."""
import argparse
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from .cli import read_json,write_json
from .evidence import source_context
from .model_cache import ModelCache,ROOT
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer
from .seeded_budget_trial import SEEDS,check_reply,payload
from .store import Store
from .usage_data import digest


ARMS = ('full','screened')
ORDER_SEED = 2026120144


def references(root):
    old = root/'content_link_screen/recall.json'
    trial = read_json(old)
    rule = trial['chosen']
    candidates = [dict(index=int(r['id'][1:]),question=r['question'],
                       full=dict(sources=r['full']['sources'],hash=r['full']['context_sha256']),
                       screened=dict(sources=r[rule]['sources'],hash=r[rule]['context_sha256']))
                  for r in trial['cases'] if r['namespace']=='conv-49']
    yield root/'official_replication_49',old,candidates
    p = root/'content_link_screen_conv42/retrieval_preview.json'
    yield root/'official_replication_42',p,read_json(p)['rows']


def prepare(run, records):
    public = read_json(run/'protocol.json')
    benchmark = read_json(run/'scores.json')
    raw_corpus = read_json(SOURCE)[public['sample_index']]['qa']
    if digest(SOURCE)!=public['source_sha256'] or benchmark['protocol']!=public or benchmark['verified_answers']!=120:
        raise ValueError('Expected the verified benchmark and original corpus')
    qids = [i for i in public['questions'] if raw_corpus[i]['category']!=5]
    ns = public['namespace']
    if [r['index'] for r in records]!=qids or len(qids)!=32:
        raise ValueError('Screening did not cover the same 32 questions')
    snapshot = run/'our_build.sqlite'
    check = digest(snapshot)
    if check!=read_json(run/'our_build.json')['snapshot_sha256']:
        raise ValueError('Screening snapshot changed')
    changed = {}
    with Store(snapshot) as store:
        raw = {r['interaction_id']:r for r in store.list_raw(ns)}
        for r in records:
            i = r['index']
            if raw_corpus[i]['question']!=r['question']:
                raise ValueError('Question differs from the frozen corpus')
            values = {}
            for arm in ARMS:
                ctx,ids = source_context([dict(source_ids=r[arm]['sources'])],raw)
                if ids!=r[arm]['sources'] or sha256(ctx.encode()).hexdigest()!=r[arm]['hash']:
                    raise ValueError('Expected the same serialized evidence as the link-screening trial')
                values[arm]=ctx,ids
            if values['full'][0]!=read_json(run/f'q{i:04}.json')['ours']['context']:
                raise ValueError('The control differs from the original answer input')
            if values['full'][0]!=values['screened'][0]:
                changed[i]=values
    if digest(snapshot)!=check:
        raise ValueError('Reading the original snapshot modified it')
    return public,raw_corpus,qids,changed


def measure(observations, qa, all_indices):
    per_q = {i:{str(seed):0 for seed in SEEDS} for i in all_indices}
    qa_class,score = author_scorer()
    for row in observations:
        q = qa[row['index']]
        label = qa_class(question=q['question'],answer=q['answer'],category=q['category'],evidence=q['evidence'])
        for answer in row['arms'].values():
            answer['f1'] = score(answer['answer'],label,False)[1]['f1']
        per_q[row['index']][str(row['seed'])] = row['arms']['screened']['f1']-row['arms']['full']['f1']
    by_seed = {str(s):100*mean(v[str(s)] for v in per_q.values()) for s in SEEDS}
    rng = np.random.default_rng(42)
    strata = [np.asarray([mean(per_q[i].values()) for i in all_indices if qa[i]['category']==c]) for c in (1,2,3,4)]
    sample = sum(rng.choice(a,(10000,len(a)),replace=True).sum(axis=1) for a in strata)/len(all_indices)
    return dict(n=len(all_indices),changed=len({row['index'] for row in observations}),by_seed_points=by_seed,
                paired_f1_delta_points=mean(by_seed.values()),
                within_dialogue_question_interval=[100*float(x) for x in np.quantile(sample,[.025,.975])]),per_q


def experiment(root,out,prepare_only=False):
    inputs = list(references(root))
    prepared = [prepare(run,rows) for run,_,rows in inputs]
    plan = dict(code_sha256=digest(Path(__file__)),seeds=list(SEEDS),order_seed=ORDER_SEED,arms=list(ARMS),
                samples={p['namespace']:dict(retrieval_sha256=digest(graph),baseline_sha256=digest(run/'scores.json'),
                                             sample=ids,changed=sorted(new))
                         for (run,graph,_),(p,_,ids,new) in zip(inputs,prepared)},
                hypothesis='The screened graph preserves most answer quality at matched decoder seeds.',
                primary='Mean paired F1 change over all 32 answerable questions in each dialogue. Identical '
                        'context and seed pairs contribute exactly zero and reuse their earlier evidence.',
                scope='The screening rule was already fixed. Both dialogues have previously published results.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The fixed-seed link-screening protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    print('Validated changed contexts:',[(p['namespace'],len(new)) for p,_,_,new in prepared],flush=True)
    if prepare_only:
        return
    cache = ModelCache(max_calls=sum(len(d) for _,_,_,d in prepared)*len(ARMS)*len(SEEDS),context_length=16384)
    pins = [read_json(run/'inference.json')['digests'] for run,_,_ in inputs]
    if any(m!=cache.digests for m in pins):
        raise ValueError('The generation model changed')
    rng = Random(ORDER_SEED)
    results = {}
    for p,qa,qids,changed in prepared:
        rows = []
        fingerprint = p['our_configuration']['tokenizer_sha256']
        for i,contexts in changed.items():
            question = qa[i]['question']
            for seed in SEEDS:
                order = list(ARMS)
                rng.shuffle(order)
                responses = {}
                for arm in order:
                    context,ids = contexts[arm]
                    request = payload(cache,context,question,ids,p['answer_temperature'],2048,seed,fingerprint)
                    key = dict(backend='ollama_seeded_chat',request=request,model_digest=cache.digests[cache.client.model])
                    raw = cache.request('screened_graph_seed',key,lambda:cache.client._request('/api/chat',request))
                    value = check_reply(cache,raw,ids)
                    responses[arm] = dict(answer=value['answer'],citations=value['source_ids'],receipt=cache.log[-1]['key'],
                                          prompt_tokens=raw['prompt_eval_count'])
                rows.append(dict(index=i,seed=seed,question=question,arms=responses))
            print(p['namespace'],f'q{i:04}',flush=True)
        summary,deltas = measure(rows,qa,qids)
        results[p['namespace']]=dict(summary=summary,per_question_deltas=deltas,cases=rows)
        print(p['namespace'],summary,flush=True)
    write_json(out/'scores.json',dict(protocol=plan,results=results,calls=cache.log,cloud_calls=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    experiment(args.runs,args.output,args.prepare_only)
