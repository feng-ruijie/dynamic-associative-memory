"""Compare forced-choice wording and exact option output on fixed evidence."""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean

from .blind_choice_trial import DIRECT_PROMPT, REFUSAL, normalized
from .choice_budget_trial import SCHEMA
from .cli import read_json, write_json
from .local_smoke import object_schema
from .model_cache import ModelCache, ROOT
from .official_pilot import SOURCE
from .official_pilot_report import verify_response
from .usage_data import digest


RUNS = (ROOT/'runs/official_pilot_40',ROOT/'runs/official_replication_49')
ARMS = ('author_free','author_enum','neutral_free','neutral_enum')


def template(context, question, choices):
    pad = ' '*28
    return (f'\n{pad}Based on the context: {context}, answer the following question. {question} '
            f'\n{pad}\n{pad}Select the correct answer: {choices[0]} or {choices[1]}  Short answer:\n{pad}')


def classify(choice, offered):
    result = normalized(choice)
    if result==normalized(offered):
        return True
    if result in {normalized(REFUSAL),'not mentioned','not specified','unknown','not stated'}:
        return False
    return None


def cases(run):
    protocol = read_json(run/'protocol.json')
    scores = read_json(run/'scores.json')
    if scores['protocol']!=protocol or scores['verified_answers']!=120:
        raise ValueError(f'Unverified benchmark: {run}')
    if digest(SOURCE)!=protocol['source_sha256']:
        raise ValueError('The data changed')
    qa = read_json(SOURCE)[protocol['sample_index']]['qa']
    cases = []
    for index in protocol['questions']:
        q = qa[index]
        if q['category'] not in (4,5):
            continue
        stored = read_json(run/f'q{index:04}.json')
        if stored['question']!=q['question']:
            raise ValueError('Question changed')
        positive = q['category']==4
        candidate = str(q['answer'] if positive else q['adversarial_answer'])
        order = [candidate,REFUSAL]
        if Random(f"42:{protocol['sample_index']}:{index}").random()<0.5:
            order.reverse()
        ours = stored['ours']
        context = ours['context']
        original_prompt = template(context,q['question'],order)
        if not positive:
            author = stored['author']
            if original_prompt!=author['prompt'].replace(author['context'],context,1):
                raise ValueError('Cannot reproduce authors\' original options and prompt')
        cases.append(dict(index=index,namespace=protocol['namespace'],question=q['question'],
                          supported=positive,candidate=candidate,order=order,context=context,
                          original_prompt=original_prompt,previous=ours if not positive else None))
    if sum(r['supported'] for r in cases)!=8 or len(cases)!=16:
        raise ValueError('Expected eight true candidates and eight traps')
    return cases,protocol


def evaluate(cache, case, temperature):
    id,ns,question,offered,options,context = (case[k] for k in ('index','namespace','question','candidate','order','context'))
    row = dict(index=id,namespace=ns,question=question,candidate=offered,options=options,supported=case['supported'])
    old = case['previous']
    if old:
        verify_response(old,cache.digests[cache.client.model],temperature,stored_prompt=case['original_prompt'])
    for arm in ARMS:
        author = arm.startswith('author_')
        messages = [dict(role='system',content='You must respond with a JSON object.' if author else DIRECT_PROMPT),
                    dict(role='user',content=case['original_prompt'] if author else
                         context+'\nQuestion: '+question+'\nOptions: '+json.dumps(options,ensure_ascii=False))]
        grammar = SCHEMA if arm.endswith('_free') else object_schema({'answer':{'type':'string','enum':options}})
        response = cache.chat(messages,grammar,'choice_format_'+arm,2048,temperature=temperature)
        value = json.loads(response['message']['content'])['answer']
        key = cache.log[-1]['key']
        if old and arm=='author_free' and (value!=old['answer'] or key!=old['answer_key']):
            raise ValueError('Native adversarial control differs from verified receipt')
        row[arm]=dict(answer=value,accepted=classify(value,offered),receipt=key,input_tokens=response['prompt_eval_count'])
    return row


def measure(rows, arm):
    supported = [r[arm]['accepted'] for r in rows if r['supported']]
    traps = [r[arm]['accepted'] for r in rows if not r['supported']]
    accepted = sum(v is True for v in supported)
    rejected = sum(v is False for v in traps)
    return dict(n=len(rows),supported_accepted=accepted,supported_count=len(supported),
                traps_rejected=rejected,trap_count=len(traps),
                balanced_accuracy=(accepted/len(supported)+rejected/len(traps))/2,
                unparsed=sum(v is None for v in supported+traps),
                mean_input_tokens=mean(r[arm]['input_tokens'] for r in rows))


def experiment(out):
    prepared = [cases(run) for run in RUNS]
    models = [read_json(run/'inference.json')['digests'] for run in RUNS]
    if models[0]!=models[1] or prepared[0][1]['choice_temperature']!=prepared[1][1]['choice_temperature']:
        raise ValueError('The benchmark arms use different models or temperatures')
    temperature = prepared[0][1]['choice_temperature']
    plan = dict(code_sha256=digest(Path(__file__)),source_sha256=digest(SOURCE),temperature=temperature,
                previous_scores={p['namespace']:digest(run/'scores.json') for run,(_,p) in zip(RUNS,prepared)},
                questions={p['namespace']:[r['index'] for r in rows] for rows,p in prepared},
                arms=list(ARMS),output_limit=2048,
                scope='Use the same stored evidence and option ordering for all arms. Each dialogue has '
                      'eight correct single-hop candidates and eight benchmark traps. Unparsed output is incorrect.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('Forced-choice format protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    cache = ModelCache(max_calls=128,context_length=16384)
    if cache.digests!=models[0]:
        raise ValueError('Local model versions changed')
    data = []
    for case_list,p in prepared:
        data.extend(evaluate(cache,case,temperature) for case in case_list)
        print('Completed formats for',p['namespace'],flush=True)
    groups = {p['namespace']:[r for r in data if r['namespace']==p['namespace']] for _,p in prepared}
    groups['pooled'] = data
    summary = {group:{arm:measure(rows,arm) for arm in ARMS} for group,rows in groups.items()}
    write_json(out/'scores.json',dict(protocol=plan,summary=summary,cases=data,calls=cache.log,cloud_calls=0))
    print(summary['pooled'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    experiment(parser.parse_args().output)
