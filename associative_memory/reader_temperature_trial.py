"""Compare temperature zero with the recorded reader on fixed evidence."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .cli import read_json, write_json
from .local_smoke import object_schema, text
from .model_cache import ModelCache, ROOT
from .official_pilot import SOURCE, digest
from .official_pilot_report import author_scorer, compact_ids
from .reader import SHORT_READER, is_refusal


def run_trial(run, output):
    protocol = read_json(run/'protocol.json')
    baseline = read_json(run/'scores.json')
    if baseline['protocol']!=protocol or baseline['verified_answers']!=3*len(protocol['questions']):
        raise ValueError('Temperature trial requires a verified baseline')
    indices = [i for i in protocol['questions'] if read_json(run/f'q{i:04}.json')['category']!=5]
    spec = dict(source_protocol_sha256=digest(run/'protocol.json'), namespace=protocol['namespace'],
                variants=dict(original=protocol['answer_temperature'], zero=0),
                questions=indices, answer_window=protocol['server_context'], max_answer_tokens=2048,
                reader_sha256=digest(Path(__file__).with_name('reader.py')),
                primary='Author word-set F1 on the recorded answerable questions.',
                secondary='Count of refusals and count of non-refusal answers with zero F1.')
    output.mkdir(parents=True,exist_ok=True)
    plan=output/'protocol.json'
    if plan.exists() and read_json(plan)!=spec:
        raise ValueError('Temperature trial input changed')
    if not plan.exists():
        write_json(plan,spec)
    cache = ModelCache(max_calls=len(indices),context_length=spec['answer_window'])
    if cache.digests!=read_json(run/'inference.json')['digests']:
        raise ValueError('Model digest changed from baseline')
    rows = []
    for i in indices:
        saved = read_json(run/f'q{i:04}.json')
        question = saved['question']
        prev = saved['ours']
        ids = compact_ids(prev['context'])
        schema = object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ids}}})
        messages = [dict(role='system',content=SHORT_READER),
                    dict(role='user',content=prev['context']+'\nQuestion: '+question)]
        cases = {}
        for tag, temperature in spec['variants'].items():
            response = cache.chat(messages,schema,'reader_temperature',spec['max_answer_tokens'],temperature=temperature)
            value = json.loads(response['message']['content'])
            receipt = cache.log[-1]['key']
            if tag=='original' and (receipt!=prev['answer_key'] or not cache.log[-1]['cached']
                                    or value['answer']!=prev['answer'] or value['source_ids']!=prev['actual_citations']):
                raise ValueError('Original response could not be verified')
            if not set(value['source_ids'])<=set(ids):
                raise ValueError('Answer used nonexistent source')
            cases[tag] = dict(answer=value['answer'], citations=value['source_ids'], receipt=receipt)
        rows.append(dict(index=i,question=question,retrieved_sources=ids,**cases))
    # Reference answers enter only after both variants have answered.
    sample = read_json(SOURCE)[protocol['sample_index']]
    qa_class, scorer = author_scorer()
    for row in rows:
        q = sample['qa'][row['index']]
        label = qa_class(question=q['question'],category=q['category'],answer=q['answer'],evidence=q['evidence'])
        row['reference'] = label.reference()
        for variant in spec['variants']:
            result = row[variant]
            result['f1'] = scorer(result['answer'],label,False)[1]['f1']
            result['refusal'] = is_refusal(result['answer'])
    measures = {}
    for variant in spec['variants']:
        cases = [r[variant] for r in rows]
        measures[variant] = dict(f1=100*mean(c['f1'] for c in cases), refusals=sum(c['refusal'] for c in cases),
                                 nonrefusal_zero_f1=sum(not c['refusal'] and c['f1']==0 for c in cases))
    write_json(output/'scores.json',dict(summary=measures,cases=rows,calls=cache.log,cloud_calls=0))
    print(spec['namespace'],measures,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_pilot_40')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run_trial(args.run,args.output)
