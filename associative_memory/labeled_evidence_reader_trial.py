"""Diagnose reader failures by supplying only the annotated source turns."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .budget import count_tokens, tokenizer_fingerprint
from .cli import read_json, write_json
from .evidence import source_context
from .local_smoke import object_schema, text
from .model_cache import ModelCache, ROOT
from .official_pilot import SOURCE, digest
from .official_pilot_report import author_scorer, compact_ids, verify_response
from .reader import SHORT_READER, is_refusal


def metrics(rows):
    stats = {'n':len(rows)}
    for arm in ('retrieved','annotated'):
        channel = [r[arm] for r in rows]
        stats[arm] = dict(f1=100*mean(r['f1'] for r in channel) if channel else None,
                          refusals=sum(r['refusal'] for r in channel),
                          contextual_tokens=mean(r['tokens'] for r in channel) if channel else None,
                          answered_with_zero_f1=sum(not r['refusal'] and r['f1']==0 for r in channel))
    comparisons = [r['annotated']['f1']-r['retrieved']['f1'] for r in rows]
    stats['better'] = sum(d>0 for d in comparisons)
    stats['worse'] = sum(d<0 for d in comparisons)
    return stats


def run_trial(run, out):
    primary = read_json(run/'protocol.json')
    scored = read_json(run/'scores.json')
    namespace = primary['namespace']
    if scored['protocol']!=primary or scored['verified_answers']!=3*len(primary['questions']):
        raise ValueError('The observed baseline must pass its evidence audit')
    if digest(SOURCE)!=primary['source_sha256']:
        raise ValueError('The scoring corpus changed')
    path = run/'system.json' if (run/'system.json').exists() else ROOT/'data/locomo'/namespace/'system.json'
    if digest(path)!=primary['system_sha256']:
        raise ValueError('The raw source manifest changed')
    history = {r['interaction_id']:r for r in read_json(path)['namespaces'][0]['raw_interactions']}
    sample = read_json(SOURCE)[primary['sample_index']]
    selected = [i for i in primary['questions'] if sample['qa'][i]['category']!=5
                and sample['qa'][i]['evidence'] and set(sample['qa'][i]['evidence'])<=set(history)]
    protocol = dict(source_sha256=primary['source_sha256'],system_sha256=primary['system_sha256'],
                    benchmark_sha256=digest(run/'protocol.json'),method_sha256=digest(Path(__file__)),
                    namespace=namespace,questions=selected,temperature=primary['answer_temperature'],
                    input_window=primary['server_context'],output_limit=2048,
                    primary='Author word-set F1, paired on all answerable pilot questions with valid source annotations.',
                    diagnostic='Scoring annotations select raw original turns for the annotated-source arm.')
    out.mkdir(parents=True,exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed)!=protocol:
        raise ValueError('Evidence diagnostic inputs changed')
    if not fixed.exists():
        write_json(fixed,protocol)

    qa_class, score = author_scorer()
    cache = ModelCache(max_calls=len(selected),context_length=protocol['input_window'])
    reference_models = read_json(run/'inference.json')['digests']
    if cache.digests!=reference_models:
        raise ValueError('Local model version changed')
    tokenizer = tokenizer_fingerprint()
    rows = []
    for index in selected:
        q = sample['qa'][index]
        saved = read_json(run/f'q{index:04}.json')
        if saved['question']!=q['question']:
            raise ValueError('Question differs from the verified baseline')
        before = saved['ours']
        verify_response(before,cache.digests[cache.client.model],protocol['temperature'],deployment_question=q['question'])
        gold_context,gold_ids = source_context([dict(source_ids=q['evidence'])],history)
        tokens = count_tokens(gold_context,tokenizer)
        if tokens>primary['our_memory_budget']:
            raise ValueError('Annotated sources exceed the original context budget')
        schema = object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':gold_ids}}})
        messages = [dict(role='system',content=SHORT_READER),
                    dict(role='user',content=gold_context+'\nQuestion: '+q['question'])]
        response = cache.chat(messages,schema,'annotated_evidence_reader',protocol['output_limit'],
                              temperature=protocol['temperature'])
        predicted = json.loads(response['message']['content'])
        if not set(predicted['source_ids'])<=set(gold_ids):
            raise ValueError('The reader cited a turn absent from the given context')
        label = qa_class(question=q['question'],answer=q['answer'],category=q['category'],evidence=q['evidence'])
        cited = compact_ids(before['context'])
        row = dict(index=index, question=q['question'], reference=label.reference(), annotated_ids=gold_ids,
                   retrieved_ids=cited, original_full_evidence=set(gold_ids)<=set(cited))
        arms = [('retrieved',before['answer'],before['context_tokens'],before['actual_citations'],before['answer_key']),
                ('annotated',predicted['answer'],tokens,predicted['source_ids'],cache.log[-1]['key'])]
        for arm, answer, length, citations, key in arms:
            row[arm]=dict(answer=answer,tokens=length,f1=score(answer,label,False)[1]['f1'],
                          refusal=is_refusal(answer),citations=citations,receipt=key)
        rows.append(row)
    summary = dict(all=metrics(rows),
                   original_full_evidence=metrics([r for r in rows if r['original_full_evidence']]),
                   original_missing_evidence=metrics([r for r in rows if not r['original_full_evidence']]))
    write_json(out/'scores.json',dict(summary=summary, cases=rows, calls=cache.log, cloud_calls=0))
    print(namespace,summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_pilot_40')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run_trial(args.run,args.output)
