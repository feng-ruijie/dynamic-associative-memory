"""Replay changed graph contexts at fixed seeds and test their shared passages."""
import argparse
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

from .cli import read_json, write_json
from .evidence import source_context
from .model_cache import ModelCache, ROOT
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer, paired
from .reader import is_refusal
from .seeded_budget_trial import SEEDS, check_reply, payload
from .store import Store
from .usage_data import digest


ARMS = ('generated','frequency_filtered','shared_sources')
ORDER_SEED = 2026120109


def prepare(run, frequency):
    protocol = read_json(run/'protocol.json')
    report = read_json(frequency)
    ns = protocol['namespace']
    scored = read_json(run/'scores.json')
    if scored['verified_answers']!=120 or scored['protocol']!=protocol or digest(SOURCE)!=protocol['source_sha256']:
        raise ValueError('The source comparison is incomplete or changed')
    original = {r['qid']:r for r in scored['cases'] if r['category']!=5}
    group = report['dialogues'][ns]['cases']
    if {r['id'] for r in group}!=set(original):
        raise ValueError('Rule contexts do not cover the same questions')
    snapshot = run/'our_build.sqlite'
    before = digest(snapshot)
    if before!=read_json(run/'our_build.json')['snapshot_sha256']:
        raise ValueError('The original snapshot changed')
    items = []
    with Store(snapshot) as store:
        raw = {r['interaction_id']:r for r in store.list_raw(ns)}
        for r in group:
            if r['arms'][ARMS[0]]['context_hash']==r['arms'][ARMS[1]]['context_hash']:
                continue
            qid = r['id']
            if r['question']!=original[qid]['question']:
                raise ValueError('The question changed')
            contexts = {}
            for arm in ARMS[:2]:
                stored = r['arms'][arm]
                context,sources = source_context([dict(source_ids=stored['sources'])],raw)
                if sources!=stored['sources'] or sha256(context.encode()).hexdigest()!=stored['context_hash']:
                    raise ValueError('The archived context did not reproduce')
                contexts[arm]=context,sources
            held = set(contexts[ARMS[0]][1]) & set(contexts[ARMS[1]][1])
            contexts['shared_sources'] = source_context([dict(source_ids=sorted(held))],raw)
            archived = read_json(run/f'{qid}.json')['ours']['context']
            if contexts['generated'][0]!=archived:
                raise ValueError('The generated-graph context differs from the original input')
            items.append((int(qid[1:]),r['question'],contexts,r['labels']))
    if digest(snapshot)!=before or not items:
        raise ValueError('Unexpected snapshot change or empty paired sample')
    return protocol,items


def experiment(run, frequency, out):
    public,data = prepare(run,frequency)
    plan = dict(code_sha256=digest(Path(__file__)),frequency_sha256=digest(frequency),
                benchmark_sha256=digest(run/'protocol.json'),namespace=public['namespace'],
                questions=[i for i,_,_,_ in data],arms=list(ARMS),seeds=list(SEEDS),order_seed=ORDER_SEED,
                hypothesis='Using the original versus filtered graph context changes F1 even when the '
                           'question and sampled decoder seed are fixed.',
                scope='Every answerable question whose complete context changed. Shared passages test '
                      'removing differing turns and shorten the prompt. Prior results on this dialogue are known.')
    out.mkdir(parents=True,exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed)!=plan:
        raise ValueError('The seeded context protocol changed')
    if not fixed.exists():
        write_json(fixed,plan)
    cache = ModelCache(max_calls=len(data)*len(SEEDS)*len(ARMS),context_length=public['server_context'])
    if cache.digests!=read_json(run/'inference.json')['digests']:
        raise ValueError('The local models changed')
    fp = public['our_configuration']['tokenizer_sha256']
    rng = Random(ORDER_SEED)
    answers = []
    for i,q,contexts,gold in data:
        for seed in SEEDS:
            order = list(ARMS)
            rng.shuffle(order)
            row = dict(index=i,question=q,seed=seed,order=order,arms={})
            for arm in order:
                ctx,ids = contexts[arm]
                request = payload(cache,ctx,q,ids,public['answer_temperature'],2048,seed,fp)
                key = dict(backend='ollama_seeded_chat',request=request,model_digest=cache.digests[cache.client.model])
                result = cache.request('entity_context_seed',key,lambda:cache.client._request('/api/chat',request))
                value = check_reply(cache,result,ids)
                row['arms'][arm] = dict(answer=value['answer'],citations=value['source_ids'],source_ids=ids,
                                        annotated_ids=sorted(set(ids)&set(gold)),receipt=cache.log[-1]['key'],
                                        input_tokens=result['prompt_eval_count'])
            answers.append(row)
        print(f'q{i:04}: all context and seed combinations complete',flush=True)
    qa = read_json(SOURCE)[public['sample_index']]['qa']
    qa_type,score = author_scorer()
    for row in answers:
        q = qa[row['index']]
        if q['question']!=row['question']:
            raise ValueError('Question changed before scoring')
        label = qa_type(question=q['question'],answer=q['answer'],category=q['category'],evidence=q['evidence'])
        row['category'] = q['category']
        for arm,value in row['arms'].items():
            value.update(f1=score(value['answer'],label,False)[1]['f1'],refusal=is_refusal(value['answer']))
    summaries = {arm:dict(f1=100*mean(r['arms'][arm]['f1'] for r in answers),
                          refusals=sum(r['arms'][arm]['refusal'] for r in answers),
                          mean_input_tokens=mean(r['arms'][arm]['input_tokens'] for r in answers)) for arm in ARMS}
    per_question = []
    for i in plan['questions']:
        rows = [r for r in answers if r['index']==i]
        group = {arm:dict(f1=mean(r['arms'][arm]['f1'] for r in rows)) for arm in ARMS}
        per_question.append(dict(index=i,category=rows[0]['category'],author=group['generated'],**group))
    contrasts = {arm:paired(per_question,arm,{r['category'] for r in per_question}) for arm in ARMS[1:]}
    write_json(out/'scores.json',dict(protocol=plan,summary=summaries,paired_vs_generated=contrasts,
                                     cases=answers,calls=cache.log,cloud_calls=0))
    print(public['namespace'],summaries,contrasts,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_replication_49')
    parser.add_argument('--frequency',type=Path,default=ROOT/'runs/entity_frequency_graph_trial/recall.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.run,args.frequency,args.output)
