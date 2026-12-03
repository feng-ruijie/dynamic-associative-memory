"""Diagnose whether literal evidence checks can reject unsupported options."""
import argparse
from collections import Counter
from math import log1p
from pathlib import Path
import re

from .blind_choice_trial import PILOT, PUBLIC, candidate_contexts
from .cli import read_json, write_json
from .evidence import clean_source
from .model_cache import ROOT
from .official_pilot import FROZEN_DB, SOURCE
from .official_pilot_report import compact_ids
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


THRESHOLDS = (0.25,0.5,0.75,1.0)
ARMS = ['direct','numbers',*[f'{mode}_{t:g}' for mode in ('union','one_turn') for t in THRESHOLDS]]
STOP = set('a an and are as at be been by for from had has have he her his how i in is it its '
           'me of on or she that the their them they this to was were what when where which who why '
           'will with would you your'.split())


def terms(value):
    words = set(re.findall(r'\w+',value.casefold()))
    return words-STOP or words


def source_index(path, ns):
    with Store(path) as store:
        return {r['interaction_id']:terms(clean_source(r)) for r in store.list_raw(ns)}


def presence(candidate, source_ids, vocabulary, counts):
    words = terms(candidate)
    weights = {w:log1p((len(vocabulary)-counts[w]+0.5)/(counts[w]+0.5)) for w in words}
    total = sum(weights[w] for w in sorted(weights))
    if not total:
        return 0,0,True
    passages = [vocabulary[sid] for sid in source_ids]
    combined = set().union(*passages)

    def recall(visible):
        return sum(weights[w] for w in sorted(words&visible))/total

    number_tokens = {w for w in words if w.isdecimal()}
    return recall(combined),max((recall(p) for p in passages),default=0),number_tokens<=combined


def evaluate(rows, vocabulary):
    counts = Counter(w for passage in vocabulary.values() for w in passage)
    outcomes = []
    for row in rows:
        union,one,numeric = presence(row['candidate'],row['source_ids'],vocabulary,counts)
        direct = row['direct']
        result = dict(row,union_coverage=union,one_turn_coverage=one,numbers_present=numeric,numbers=direct and numeric)
        for mode,score in [('union',union),('one_turn',one)]:
            for t in THRESHOLDS:
                result[f'{mode}_{t:g}'] = direct and score+1e-12>=t
        outcomes.append(result)
    return outcomes


def summary(rows):
    true = [r for r in rows if r['supported']]
    traps = [r for r in rows if not r['supported']]
    values = {}
    for arm in ARMS:
        positives = sum(r[arm] for r in true)
        negatives = sum(not r[arm] for r in traps)
        values[arm] = dict(accepted_supported=positives,rejected_traps=negatives,
                           positive_n=len(true),negative_n=len(traps),
                           balanced_accuracy=(positives/len(true)+negatives/len(traps))/2)
    return values


def experiment(blind, out):
    previous = read_json(blind/'scores.json')
    records = []
    for i in previous['protocol']['development']:
        example = read_json(PILOT/f'q{i:04}.json')
        records.append(dict(index=i,candidate=example['candidate'],question=example['question'],
                            supported=example['supported_label'],direct=example['initial_accepted'],
                            source_ids=compact_ids(example['context'])))
    train = evaluate(records,source_index(FROZEN_DB,'conv-26'))
    dev = summary(train)
    candidates = [m for m in ARMS if dev[m]['accepted_supported']==dev['direct']['accepted_supported']]
    chosen = max(candidates,key=lambda m:dev[m]['balanced_accuracy'])

    config = read_json(PUBLIC/'protocol.json')
    qa = read_json(SOURCE)[config['sample_index']]['qa']
    cache = OfflineEmbeddingCache(config['our_configuration']['embedding_digest'])
    contexts = candidate_contexts(PUBLIC,qa,previous['protocol']['test'],cache)
    data = []
    for row in previous['test_cases']:
        context = contexts[row['index']]
        if context['context_hash']!=row['context_sha256']:
            raise ValueError('Previously tested context changed')
        data.append(dict(index=row['index'],candidate=row['candidate'],question=row['question'],
                         supported=row['supported_label'],direct=row['direct'],source_ids=context['source_ids']))
    holdout = evaluate(data,source_index(PUBLIC/'our_build.sqlite',config['namespace']))
    result = summary(holdout)
    out.parent.mkdir(parents=True,exist_ok=True)
    write_json(out,dict(code_sha256=digest(Path(__file__)),input_sha256=digest(blind/'scores.json'),chosen=chosen,
                       development=dev,test=result,development_cases=train,test_cases=holdout,
                       study='Previously searched questions. Candidate term presence in selected original turns '
                             'is a lexical proxy. Thresholds are selected on conv-26 with no lost true candidates.',
                       model_requests=0))
    print('Chosen:',chosen,'test direct:',result['direct'],'test chosen:',result[chosen],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blind',type=Path,default=ROOT/'runs/blind_choice_mixed')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.blind,args.output)
