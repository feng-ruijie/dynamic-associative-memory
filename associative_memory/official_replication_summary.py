"""Combine verified paired comparisons while retaining the dialogue-level results."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from .cli import read_json, write_json
from .model_cache import ROOT
from .official_pilot import SOURCE
from .usage_data import digest


ARMS = ('author','ours','shared_reader')
MATCHED_SETTINGS = ('implementation_commit','upstream_files','generator','think','server_context',
                    'author_retrieve_k','author_refresh_index','our_memory_budget','answer_temperature',
                    'choice_temperature','arms','source_sha256')


def load_verified(folder, corpus):
    protocol = read_json(folder/'protocol.json')
    inference = read_json(folder/'inference.json')
    scores = read_json(folder/'scores.json')
    if (not inference.get('complete') or inference['cloud_calls']!=0 or scores['protocol']!=protocol
            or scores['verified_answers']!=3*len(protocol['questions'])
            or inference['namespace']!=protocol['namespace'] or digest(SOURCE)!=protocol['source_sha256']):
        raise ValueError(f'Incomplete or unverified comparison: {folder}')
    sample = corpus[protocol['sample_index']]
    if sample['sample_id']!=protocol['namespace']:
        raise ValueError(f'The scored comparison uses a different dialogue: {folder}')
    cases = scores['cases']
    if [int(row['qid'][1:]) for row in cases]!=protocol['questions']:
        raise ValueError(f'Question IDs differ from frozen sample: {folder}')
    if Counter(r['category'] for r in cases)!={i:8 for i in range(1,6)}:
        raise ValueError(f'The comparison does not contain eight questions per category: {folder}')
    for row in cases:
        idx = int(row['qid'][1:])
        reference = sample['qa'][idx]
        if row['question']!=reference['question'] or row['category']!=reference['category']:
            raise ValueError(f'The scored questions changed from the dataset: {folder}')
        if set(ARMS)-set(row):
            raise ValueError(f'Missing a paired model response: {folder}')
    return protocol,inference,scores


def counts(cases, arm):
    regular = [r for r in cases if r['category']!=5]
    adversarial = [r for r in cases if r['category']==5]
    known = [r[arm]['evidence_recall'] for r in regular if r[arm]['evidence_recall'] is not None]
    return dict(answerable_n=len(regular),all_n=len(cases),adversarial_n=len(adversarial),
                answerable_f1=100*mean(r[arm]['f1'] for r in regular),
                all_f1=100*mean(r[arm]['f1'] for r in cases),
                answerable_refusals=sum(r[arm]['refusal_like'] for r in regular),
                adversarial_correct=sum(r[arm]['adversarial_correct'] for r in adversarial),
                annotated_questions=len(known),evidence_recall=100*mean(known) if known else None,
                evidence_tokens=mean(r[arm]['context_tokens'] for r in cases))


def summarize(folders, output):
    if len(folders)<2:
        raise ValueError('A replication summary requires two or more completed dialogues')
    corpus = read_json(SOURCE)
    first, digests, scorer = None,None,None
    by_dialogue, all_cases = {}, []
    for folder in folders:
        protocol,inference,scores = load_verified(folder,corpus)
        name = protocol['namespace']
        if name in by_dialogue:
            raise ValueError('Do not count the same dialogue twice')
        settings = {key:protocol[key] for key in MATCHED_SETTINGS}
        if first is None:
            first,digests,scorer = settings,inference['digests'],scores['scorer_sha256']
        if settings!=first or inference['digests']!=digests or scores['scorer_sha256']!=scorer:
            raise ValueError('Model, original implementation, scorer, or generation settings differ')
        cases = scores['cases']
        all_cases.extend(cases)
        by_dialogue[name] = dict(methods={arm:counts(cases,arm) for arm in ARMS},
                                 paired_effect=scores['paired']['ours'],
                                 build_fallbacks=scores['official_build_fallback_counts'],
                                 scores_sha256=digest(folder/'scores.json'),
                                 protocol_sha256=digest(folder/'protocol.json'))
    arms = {arm:counts(all_cases,arm) for arm in ARMS}
    total = dict(n_dialogues=len(by_dialogue),by_dialogue=by_dialogue,overall=arms,
                 weights='Every dialogue contributes eight equally weighted questions per category.',
                 answerable_gain_points=arms['ours']['answerable_f1']-arms['author']['answerable_f1'],
                 all_gain_points=arms['ours']['all_f1']-arms['author']['all_f1'],
                 model_digests=digests,scorer_sha256=scorer,cloud_calls=0,
                 scope='These dialogues and the fixed local model only. Dialogue-level results accompany pooled scores.')
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,total)
    print({name:entry['methods'] for name,entry in by_dialogue.items()},flush=True)
    print('Combined:',arms,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,nargs='+',default=[ROOT/'runs/official_pilot_40',ROOT/'runs/official_replication_49'])
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    summarize(args.runs,args.output)
