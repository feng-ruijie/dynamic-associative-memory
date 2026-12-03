"""Compare evidence budgets with explicitly fixed decoding seeds."""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean

from .budget import count_tokens, tokenizer_fingerprint
from .cli import read_json, write_json
from .excerpt_budget_trial import prepare
from .local_model import LocalModelError
from .local_smoke import object_schema, text
from .model_cache import ModelCache, ROOT, canonical
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer, compact_ids, paired
from .reader import SHORT_READER, is_refusal
from .usage_data import digest


SEEDS = (181,947)
SAMPLE_SEED = 2026112220
ARMS = ('full','short')


def payload(cache, context, question, source_ids, temperature, max_output, seed, tokenizer_hash):
    schema = object_schema({'answer':text(),'source_ids':{'type':'array','items':{
            'type':'string','enum':source_ids}}})
    messages = [dict(role='system',content=SHORT_READER),
                dict(role='user',content=context+'\nQuestion: '+question)]
    if count_tokens(canonical(messages),tokenizer_hash)+max_output+128>cache.client.context_length:
        raise ValueError('The seeded request exceeds the original input window')
    return dict(model=cache.client.model,messages=messages,think=False,stream=False,keep_alive='5m',
                options=dict(num_ctx=cache.client.context_length,num_predict=max_output,temperature=temperature,
                             seed=seed),format=schema)


def check_reply(cache, response, source_ids):
    if response.get('model')!=cache.client.model or response.get('done') is not True or response.get('done_reason')!='stop':
        raise LocalModelError('Seeded generation did not finish normally')
    value = json.loads(response['message']['content'])
    if (not isinstance(value.get('answer'),str) or not value['answer'].strip()
            or not isinstance(value.get('source_ids'),list) or not set(value['source_ids'])<=set(source_ids)):
        raise LocalModelError('Seeded generation returned invalid answer or citations')
    return value


def experiment(run, budget_run, out):
    public = read_json(run/'protocol.json')
    prior = read_json(budget_run/'scores.json')
    inherited = prior['protocol']
    if inherited['benchmark_sha256']!=digest(run/'protocol.json') or digest(SOURCE)!=public['source_sha256']:
        raise ValueError('The budget comparison and official dataset differ')
    qa = read_json(SOURCE)[public['sample_index']]['qa']
    rng = Random(SAMPLE_SEED)
    chosen = sorted(i for cat in (1,2,3,4)
                    for i in rng.sample([idx for idx in inherited['questions'] if qa[idx]['category']==cat],4))
    plan = dict(code_sha256=digest(Path(__file__)),benchmark_sha256=digest(run/'protocol.json'),
                budget_result_sha256=digest(budget_run/'scores.json'),namespace=inherited['namespace'],
                original_budget=inherited['baseline_budget'],budget=inherited['lower_budget'],
                sample_seed=SAMPLE_SEED,questions=chosen,seeds=list(SEEDS),temperature=inherited['temperature'],
                primary='Paired author word-set F1 for each decoding seed and mean per question across both seeds.',
                scope='Four previously examined answerable questions per category, selected without using scores.')
    out.mkdir(parents=True,exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed)!=plan:
        raise ValueError('Seeded trial protocol changed')
    if not fixed.exists():
        write_json(fixed,plan)
    ready = prepare(run,plan,[r for r in prior['cases'] if r['index'] in chosen])
    if len(ready)!=len(chosen) or {row['index'] for row,_,_ in ready}!=set(chosen):
        raise ValueError('The seeded sample did not reproduce its fixed question list')
    cache = ModelCache(max_calls=len(ready)*len(SEEDS)*2,context_length=inherited['window'])
    if cache.digests!=read_json(run/'inference.json')['digests']:
        raise ValueError('The current models differ from the original benchmark')
    fp = tokenizer_fingerprint()
    observations = []
    audit_requests = []
    for old,short,_ in ready:
        index,question = old['index'],old['question']
        saved = read_json(run/f'q{index:04}.json')
        if saved['question']!=question or saved['ours']['answer_key']!=old['original']['receipt']:
            raise ValueError('The original full context differs from the recorded baseline')
        full = saved['ours']['context']
        contexts = {'full':(full,compact_ids(full)),'short':(short['context'],short['source_ids'])}
        for seed in SEEDS:
            order = list(ARMS)
            rng.shuffle(order)
            row = dict(index=index,seed=seed,question=question,order=order)
            for arm in order:
                ctx,ids = contexts[arm]
                request = payload(cache,ctx,question,ids,plan['temperature'],inherited['output_limit'],seed,fp)
                key = dict(backend='ollama_seeded_chat',request=request,model_digest=cache.digests[cache.client.model])
                result = cache.request('seeded_budget_reader',key,lambda:cache.client._request('/api/chat',request))
                value = check_reply(cache,result,ids)
                row[arm] = dict(answer=value['answer'],citations=value['source_ids'],receipt=cache.log[-1]['key'],
                                input_tokens=result['prompt_eval_count'])
                if index==chosen[0] and seed==SEEDS[0]:
                    repeat = check_reply(cache,cache.client._request('/api/chat',request),ids)
                    audit_requests.append(dict(arm=arm,case=index,seed=seed,exact_repeat=repeat==value))
            observations.append(row)
        print(f'Completed both seeds for q{index:04}',flush=True)
    qa_class,score = author_scorer()
    for row in observations:
        q = qa[row['index']]
        if q['question']!=row['question']:
            raise ValueError('The question differs from the frozen benchmark')
        label = qa_class(question=q['question'],answer=q['answer'],category=q['category'],evidence=q['evidence'])
        row['category'] = q['category']
        for arm in ARMS:
            result = row[arm]
            result.update(f1=score(result['answer'],label,False)[1]['f1'],refusal=is_refusal(result['answer']))

    def summary(rows):
        grouped = {arm:dict(f1=100*mean(r[arm]['f1'] for r in rows),refusals=sum(r[arm]['refusal'] for r in rows))
                   for arm in ARMS}
        grouped['short_minus_full']=100*mean(r['short']['f1']-r['full']['f1'] for r in rows)
        return grouped

    original = [r for r in prior['cases'] if r['index'] in chosen]
    per_question = []
    for i in chosen:
        group = [r for r in observations if r['index']==i]
        per_question.append(dict(category=qa[i]['category'],author=dict(f1=mean(r['full']['f1'] for r in group)),
                                 short=dict(f1=mean(r['short']['f1'] for r in group))))
    report = dict(by_seed={str(seed):summary([r for r in observations if r['seed']==seed]) for seed in SEEDS},
                  combined=summary(observations),question_interval=paired(per_question,'short',{1,2,3,4}),
                  original_unseeded_subset=summary([dict(full=r['original'],short=r['lower']) for r in original]))
    write_json(out/'scores.json',dict(protocol=plan,summary=report,reproducibility_witness=audit_requests,
                                     cases=observations,calls=cache.log,cloud_calls=0))
    print(public['namespace'],report,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_pilot_40')
    parser.add_argument('--budget-run',type=Path,default=ROOT/'runs/answer_budget_conv26')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.run,args.budget_run,args.output)
