"""Check whether the shorter evidence budget helps at both decoding temperatures."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .cli import read_json, write_json
from .excerpt_budget_trial import prepare
from .local_smoke import object_schema, text
from .model_cache import ModelCache, ROOT
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer, paired
from .reader import SHORT_READER, is_refusal
from .usage_data import digest


def experiment(run, budget_run, temperature_run, out):
    protocol = read_json(run/'protocol.json')
    budget = read_json(budget_run/'scores.json')
    temperatures = read_json(temperature_run/'scores.json')
    inherited = budget['protocol']
    temp_protocol = read_json(temperature_run/'protocol.json')
    if (inherited['benchmark_sha256']!=digest(run/'protocol.json')
            or temp_protocol['source_protocol_sha256']!=digest(run/'protocol.json')
            or inherited['temperature']!=temp_protocol['variants']['original']
            or digest(SOURCE)!=protocol['source_sha256']):
        raise ValueError('The first three experiment arms have different settings')
    if inherited['questions']!=temp_protocol['questions']:
        raise ValueError('The baseline experiments use different question sets')
    plan = dict(code_sha256=digest(Path(__file__)),benchmark_sha256=digest(run/'protocol.json'),
                baseline_sha256=digest(budget_run/'scores.json'),temperature_sha256=digest(temperature_run/'scores.json'),
                namespace=inherited['namespace'],original_budget=inherited['baseline_budget'],
                budget=inherited['lower_budget'],questions=inherited['questions'],
                temperatures=[temp_protocol['variants']['original'],temp_protocol['variants']['zero']],
                primary='Compare exact same original and short evidence at both temperatures for all answerable questions.')
    out.mkdir(parents=True,exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed)!=plan:
        raise ValueError('The budget and temperature protocol changed')
    if not fixed.exists():
        write_json(fixed,plan)
    pending = prepare(run,plan,budget['cases'])
    existing = {r['index']:r for r in temperatures['cases']}
    cache = ModelCache(max_calls=len(pending),context_length=inherited['window'])
    if cache.digests!=read_json(run/'inference.json')['digests']:
        raise ValueError('The local generation model changed')
    rows = []
    for case,retrieved,_ in pending:
        index = case['index']
        question = case['question']
        control = existing[index]
        if control['question']!=question or control['original']['receipt']!=case['original']['receipt']:
            raise ValueError('Prior 2000-token baseline differs from the budget test')
        ids = retrieved['source_ids']
        schema = object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ids}}})
        messages = [dict(role='system',content=SHORT_READER),
                    dict(role='user',content=retrieved['context']+'\nQuestion: '+question)]
        reply = cache.chat(messages,schema,'short_reader_temperature',inherited['output_limit'],
                              temperature=temp_protocol['variants']['zero'])
        value = json.loads(reply['message']['content'])
        if not set(value['source_ids'])<=set(ids):
            raise ValueError('Reader cited a source outside the context')
        rows.append(dict(index=index,question=question,full_original=case['original'],short_original=case['lower'],
                         full_zero=control['zero'],short_zero=dict(answer=value['answer'],citations=value['source_ids'],
                                                                  receipt=cache.log[-1]['key'])))
    qa = read_json(SOURCE)[protocol['sample_index']]['qa']
    qa_class, score = author_scorer()
    for row in rows:
        q = qa[row['index']]
        if q['question']!=row['question']:
            raise ValueError('Question differs from the official dataset')
        label = qa_class(question=q['question'],answer=q['answer'],category=q['category'],evidence=q['evidence'])
        short = row['short_zero']
        short.update(f1=score(short['answer'],label,False)[1]['f1'],refusal=is_refusal(short['answer']))
        row['category'] = q['category']
    summary = {arm:dict(f1=100*mean(r[arm]['f1'] for r in rows),refusals=sum(r[arm]['refusal'] for r in rows))
               for arm in ('full_original','short_original','full_zero','short_zero')}
    contrasts = {}
    for decoding in ('original','zero'):
        pairs = [dict(category=r['category'],author=r['full_'+decoding],lower=r['short_'+decoding]) for r in rows]
        contrasts[decoding]=paired(pairs,'lower',{1,2,3,4})
    write_json(out/'scores.json',dict(protocol=plan,summary=summary,short_minus_full=contrasts,
                                     cases=rows,calls=cache.log,cloud_calls=0))
    print(protocol['namespace'],summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_pilot_40')
    parser.add_argument('--budget-run',type=Path,default=ROOT/'runs/answer_budget_conv26')
    parser.add_argument('--temperature-run',type=Path,default=ROOT/'runs/reader_temperature_conv26')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.run,args.budget_run,args.temperature_run,args.output)
