"""Combine paired answer comparisons without pooling different question sets."""
import argparse
from pathlib import Path
from statistics import mean

from .cli import read_json, write_json
from .model_cache import ROOT
from .official_pilot import SOURCE
from .official_pilot_report import paired
from .usage_data import digest


TRIALS = {
    'shorter_whole_turns':('answer_budget_conv26','original','lower'),
    'verbatim_excerpts':('excerpt_budget_conv26','whole','excerpt'),
    'priority_session_order':('session_order_conv26','chronology','session_priority'),
    'quote_first':('quote_first_conv26','plain','quote_first'),
    'quote_required':('quote_first_conv26','plain','quote_required'),
}


def joined_budget_summary(source, regular, adversarial, qa):
    public = read_json(source/'protocol.json')
    original = read_json(source/'scores.json')
    short = read_json(regular/'scores.json')
    choice = read_json(adversarial/'scores.json')
    plan_hash = digest(source/'protocol.json')
    if original['protocol']!=public or any(r['protocol']['benchmark_sha256']!=plan_hash for r in (short,choice)):
        raise ValueError('Answerable and forced-choice results refer to different questions')
    outcomes = {r['index']:r for r in short['cases']+choice['cases']}
    if len(outcomes)!=len(short['cases'])+len(choice['cases']) or set(outcomes)!=set(public['questions']):
        raise ValueError('Budget comparisons must cover the full benchmark exactly once')
    original_by_id = {int(r['qid'][1:]):r for r in original['cases']}
    cases = []
    for index in public['questions']:
        reference,lower = original_by_id[index],outcomes[index]
        if reference['question']!=lower['question'] or lower['question']!=qa[index]['question']:
            raise ValueError('Question changed in the joined benchmark')
        if lower['original']['answer']!=reference['ours']['answer'] or lower['original']['f1']!=reference['ours']['f1']:
            raise ValueError('The longer-context baseline differs from the full 40-question result')
        cases.append(dict(category=qa[index]['category'],query_id=reference['qid'],
                          author=dict(f1=reference['author']['f1']),
                          original=dict(f1=lower['original']['f1']),lower=dict(f1=lower['lower']['f1'])))
    contrast = [dict(row,author=row['original']) for row in cases]
    return dict(n=len(cases),original_f1=100*mean(r['original']['f1'] for r in cases),
                lower_f1=100*mean(r['lower']['f1'] for r in cases),author_f1=100*mean(r['author']['f1'] for r in cases),
                correct_adversarial={k:choice['summary'][k]['correct'] for k in ('original','lower')},
                lower_vs_original=paired(contrast,'lower',{1,2,3,4,5}),
                lower_vs_author=paired(cases,'lower',{1,2,3,4,5}),
                input_hashes=[digest(folder/'scores.json') for folder in (source,regular,adversarial)])


def report(root, output):
    source = root/'official_pilot_40'
    fixed = read_json(source/'protocol.json')
    if digest(SOURCE)!=fixed['source_sha256']:
        raise ValueError('The frozen question source changed')
    qa = read_json(SOURCE)[fixed['sample_index']]['qa']
    expected = {i for i in fixed['questions'] if qa[i]['category']!=5}
    comparisons = {}
    for name,(directory,control,test) in TRIALS.items():
        path = root/directory/'scores.json'
        result = read_json(path)
        if result['protocol']['benchmark_sha256']!=digest(source/'protocol.json'):
            raise ValueError(f'Different benchmark in {directory}')
        cases = result['cases']
        indices = [row['index'] for row in cases]
        if len(indices)!=len(expected) or set(indices)!=expected:
            raise ValueError(f'Incomplete paired sample in {directory}')
        for row in cases:
            if row['question']!=qa[row['index']]['question']:
                raise ValueError(f'Question text changed in {directory}')
        rows = [dict(category=qa[row['index']]['category'],
                     author=dict(f1=row[control]['f1']),candidate=dict(f1=row[test]['f1']))
                for row in cases]
        cats = {row['category'] for row in rows}
        comparisons[name] = dict(control=control,variant=test,source_sha256=digest(path),
                                 control_f1=result['summary'][control]['f1'],variant_f1=result['summary'][test]['f1'],
                                 control_refusals=result['summary'][control]['refusals'],
                                 variant_refusals=result['summary'][test]['refusals'],
                                 difference=paired(rows,'candidate',cats))
        delta = comparisons[name]['difference']
        print(name,round(delta['delta_points'],2),delta['within_conversation_bootstrap_95'],flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,dict(namespace=fixed['namespace'],questions=len(expected),comparisons=comparisons,
                           all_40_budget=joined_budget_summary(source,root/'answer_budget_conv26',root/'choice_budget_conv26',qa),
                           scope='Paired, stratified bootstrap intervals describe question sensitivity within '
                                 'one previously examined conversation. All exploratory variants are shown.'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    report(args.runs,args.output)
