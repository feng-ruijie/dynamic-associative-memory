"""Fuse original-message and grounded-fact rankings on a new LoCoMo question split."""
import argparse
from hashlib import sha256
from pathlib import Path
from random import Random

from associative_memory.cli import read_json, write_json
from associative_memory.fact_retrieval import FactIndex, RANK_OFFSET
from associative_memory.official_pilot import HASHES, SOURCE
from associative_memory.official_pilot_report import author_scorer
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_automatic_links_trial import get_reader
from scripts.live_locomo_fact_read import ANSWER_TOKENS, BATCH, PROMPT, pack, summarize
from scripts.live_locomo_fact_write import DATA_SHA, DIALOGUES, turns_for
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash


SEED = 2026121082
PER_CATEGORY = 5
CONDITIONS = (('history',600),('history',1400),('fusion',400),('fusion',600),('fusion',1400))


def register(args, previous, facts):
    prior = previous['protocol']
    if (file_hash(SOURCE)!=DATA_SHA or prior['data_sha256']!=DATA_SHA
            or facts['protocol']['data_sha256']!=DATA_SHA or prior['facts_sha256']!=file_hash(args.facts)
            or prior['model_revision']!=MODEL_REVISION or prior['weights']!=list(SHARD_HASHES)
            or prior['read_prompt']!=PROMPT or prior['batch_size']!=BATCH
            or prior['answer_tokens']!=ANSWER_TOKENS):
        raise ValueError('The frozen facts, dataset, or reader differs')
    data = {row['sample_id']:row for row in read_json(SOURCE)}
    streams = {name:turns_for(data[name]) for name in DIALOGUES}
    cases = [dict(row,split='repeat') for row in prior['cases'] if row['split']=='heldout']
    for dialogue in DIALOGUES:
        seen = {r['question'].strip().casefold() for r in prior['cases'] if r['dialogue']==dialogue}
        ids = {r['turn_id'] for r in streams[dialogue]}
        for category in range(1,6):
            pool = {}
            for index,item in enumerate(data[dialogue]['qa']):
                question_key = item['question'].strip().casefold()
                if (item['category']==category and question_key not in seen
                        and (category==5 or item.get('answer') is not None)):
                    pool.setdefault(question_key,index)
            selected = Random(f'{SEED}:{dialogue}:{category}').sample(list(pool.values()),min(PER_CATEGORY,len(pool)))
            for index in sorted(selected):
                item = data[dialogue]['qa'][index]
                cases.append(dict(split='new',dialogue=dialogue,index=index,category=category,
                                  question=item['question'],evidence=[s for s in item.get('evidence',[]) if s in ids]))
    plan = dict(code_sha256=file_hash(Path(__file__)),index_sha256=file_hash(Path('associative_memory/fact_retrieval.py')),
                data_sha256=DATA_SHA,prior_sha256=file_hash(args.prior),facts_sha256=file_hash(args.facts),
                model_revision=MODEL_REVISION,weights=list(SHARD_HASHES),read_prompt=PROMPT,
                batch_size=BATCH,answer_tokens=ANSWER_TOKENS,encoder_sha256=EMBED_SHA,
                encoder_code_sha256=file_hash(args.encoder),scorer_sha256=HASHES['utils.py'],
                rank_offset=RANK_OFFSET,conditions=[list(c) for c in CONDITIONS],cases=cases,seed=SEED,
                scope='Reciprocal rank fusion of two source lists with one vote per source and view. '
                      'The original turn is rendered for both the ordinary and fused readers. Repeat the '
                      'previous held-out set and freeze a disjoint question sample in the same dialogues.')
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output/'protocol.json'
    if path.is_file() and read_json(path)!=plan:
        raise ValueError('The frozen fusion experiment changed')
    write_json(path,plan)
    print('FUSION_REGISTERED',sum(r['split']=='repeat' for r in cases),
          sum(r['split']=='new' for r in cases),'questions',flush=True)
    return plan,streams,data


def score_rows(fresh_rows, reader, previous, samples):
    answers = {row['request_sha256']:row['answer'] for row in previous['rows']}
    requests = {}
    for row in fresh_rows:
        digest = sha256(row['message'].encode()).hexdigest()
        row['request_sha256'] = digest
        if digest not in answers:
            requests[digest] = row['message']
    generated = reader.generate_many(PROMPT,list(requests.values()),ANSWER_TOKENS,BATCH) if requests else []
    answers.update(zip(requests,generated,strict=True))
    qa,official = author_scorer()
    for row in fresh_rows:
        source = samples[row['dialogue']]['qa'][row['index']]
        label = qa(question=row['question'],category=row['category'],answer=source.get('answer'),
                   adversarial_answer=source.get('adversarial_answer'),evidence=source['evidence'])
        reply = answers[row['request_sha256']]
        reference,stats = official(reply,label,False)
        gold = set(row['evidence'])
        row.update(answer=reply,reference=reference,f1=stats['f1'],exact=stats['exact_match'],
                   evidence_recall=len(gold&set(row['sources']))/len(gold) if gold else 0,
                   adversarial_correct=stats.get('adversarial_correct',0))
        del row['message']
    return len(requests)


def experiment(args):
    previous,facts = read_json(args.prior),read_json(args.facts)
    plan,streams,samples = register(args,previous,facts)
    if args.prepare_only:
        return
    claims = {(row['dialogue'],row['id']):row['facts'] for row in facts['rows']}
    prior_keys = {(q['dialogue'],q['index']) for q in plan['cases'] if q['split']=='repeat'}
    fixed = [dict(row,split='repeat') for row in previous['rows']
             if row['policy']=='history' and (row['dialogue'],row['index']) in prior_keys]
    if len(fixed)!=2*len(prior_keys) or len({(r['dialogue'],r['index'],r['cap']) for r in fixed})!=len(fixed):
        raise ValueError('The repeated question set does not have both fixed controls')
    reader = get_reader(args)
    encoder = get_encoder(args.encoder)
    fresh = []
    for dialogue,turns in streams.items():
        index = FactIndex(turns,{row['turn_id']:claims[dialogue,row['turn_id']] for row in turns
                                 if (dialogue,row['turn_id']) in claims},encoder)
        for case in plan['cases']:
            if case['dialogue']!=dialogue:
                continue
            conditions = tuple(c for c in CONDITIONS if case['split']=='new' or c[0]=='fusion')
            fresh.extend(dict(case,**r) for r in pack(index,case['question'],len(turns),reader.tokenizer,conditions))
        print('FUSION_RETRIEVED',dialogue,len(fresh),flush=True)
    if len(fresh)+len(fixed)!=len(plan['cases'])*len(CONDITIONS):
        raise ValueError('The fusion comparison omitted registered conditions')
    generated = score_rows(fresh,reader,previous,samples)
    rows = fixed+fresh
    groups = []
    for split in ('repeat','new'):
        for group in summarize([r for r in rows if r['split']==split],CONDITIONS):
            groups.append(dict(group,split=split))
    write_json(args.output/'results.json',dict(protocol=plan,rows=rows,summary=groups,generated=generated))
    print([g for g in groups if g['subset'] in ('all','answerable')],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--facts',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    if not args.prepare_only and args.model_dir is None:
        parser.error('reading needs --model-dir')
    experiment(args)
