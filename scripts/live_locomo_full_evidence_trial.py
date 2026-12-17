"""Keep complete source turns after atomic retrieval and test an unseen question split."""
import argparse
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

from associative_memory.blind_choice_trial import normalized
from associative_memory.cli import read_json, write_json
from associative_memory.fact_retrieval import FactIndex
from associative_memory.official_pilot import HASHES, SOURCE
from associative_memory.official_pilot_report import author_scorer
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_automatic_links_trial import get_reader
from scripts.live_locomo_fact_read import BATCH, ANSWER_TOKENS, PROMPT, pack
from scripts.live_locomo_fact_write import DATA_SHA, DIALOGUES, turns_for
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash


SEED = 2026121081
PER_CATEGORY = 5
CONDITIONS = (('history',600),('history',1400),('atom',400),('atom',600),('atom',1400),
              ('atom_full',400),('atom_full',600),('atom_full',1400))


def register(args, previous, facts):
    prior = previous['protocol']
    if (file_hash(SOURCE)!=DATA_SHA or facts['protocol']['data_sha256']!=DATA_SHA
            or previous['facts_sha256']!=file_hash(args.facts) or prior['data_sha256']!=DATA_SHA
            or prior['reader_revision']!=MODEL_REVISION or prior['reader_weights']!=list(SHARD_HASHES)
            or prior['prompt']!=PROMPT or prior['batch_size']!=BATCH or prior['answer_tokens']!=ANSWER_TOKENS):
        raise ValueError('The prior comparison uses a different writer, source, or reader')
    samples = {s['sample_id']:s for s in read_json(SOURCE)}
    streams = {name:turns_for(samples[name]) for name in DIALOGUES}
    fixed = [dict(r,split='previous') for r in prior['queries']]
    heldout = []
    for name in DIALOGUES:
        used = {r['question'].strip().casefold() for r in fixed if r['dialogue']==name}
        ids = {r['turn_id'] for r in streams[name]}
        for category in range(1,6):
            pool = {}
            for i,item in enumerate(samples[name]['qa']):
                key = item['question'].strip().casefold()
                if item['category']==category and key not in used and (category==5 or item.get('answer') is not None):
                    pool.setdefault(key,i)
            selected = Random(f'{SEED}:{name}:{category}').sample(list(pool.values()),min(PER_CATEGORY,len(pool)))
            for i in sorted(selected):
                item = samples[name]['qa'][i]
                heldout.append(dict(split='heldout',dialogue=name,index=i,category=category,
                                    question=item['question'],evidence=[s for s in item.get('evidence',[]) if s in ids]))
    plan = dict(code_sha256=file_hash(Path(__file__)),
                index_sha256=file_hash(Path('associative_memory/fact_retrieval.py')),
                data_sha256=DATA_SHA,facts_sha256=file_hash(args.facts),
                prior_sha256=file_hash(args.prior),audit_sha256=file_hash(args.audit),
                model_revision=MODEL_REVISION,weights=list(SHARD_HASHES),read_prompt=PROMPT,
                batch_size=BATCH,answer_tokens=ANSWER_TOKENS,encoder_sha256=EMBED_SHA,
                encoder_code_sha256=file_hash(args.encoder),scorer_sha256=HASHES['utils.py'],
                seed=SEED,conditions=[list(c) for c in CONDITIONS],cases=fixed+heldout,
                scope='Keep the saved fact extractor and speaker-specific index. For full-evidence retrieval, '
                      'use fact similarity for selection and render the entire source turn in the same token budget. '
                      'Evaluate the original question set and distinct frozen questions from the same dialogues.')
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output/'protocol.json'
    if path.is_file() and read_json(path)!=plan:
        raise ValueError('The full-evidence registration changed')
    write_json(path,plan)
    print('FULL_EVIDENCE_REGISTERED',len(fixed),len(heldout),'questions',flush=True)
    return plan,streams,samples


def old_results(plan, previous, audit):
    keys = {(q['dialogue'],q['index']) for q in plan['cases'] if q['split']=='previous'}
    controls = {c for c in CONDITIONS if c[0]!='atom_full'}
    context_audit = {(r['dialogue'],r['index'],r['policy'],r['cap']):r for r in audit['rows']}
    rows = [dict(r,split='previous',literal=ctx['literal_value'],short=ctx['short'],
                 refusal=ctx['refusal'])
            for r in previous['rows'] if (r['policy'],r['cap']) in controls
            for ctx in [context_audit[r['dialogue'],r['index'],r['policy'],r['cap']]]]
    unique = {(r['dialogue'],r['index'],r['policy'],r['cap']) for r in rows}
    if len(rows)!=len(keys)*len(controls) or unique!={(d,i,p,c) for d,i in keys for p,c in controls}:
        raise ValueError('The baseline does not cover the original frozen cases')
    return rows


def summarize(rows):
    history = {(r['split'],r['dialogue'],r['index'],r['cap']):r for r in rows if r['policy']=='history'}
    groups = []
    for split in ('previous','heldout'):
        for policy,cap in CONDITIONS:
            for subset in ('all','answerable',1,2,3,4,5):
                group = [r for r in rows if (r['split'],r['policy'],r['cap'])==(split,policy,cap)
                         and (subset=='all' or subset=='answerable' and r['category']!=5 or subset==r['category'])]
                annotated = [r for r in group if r['evidence'] and r['category']!=5]
                pairs = [(r['f1'],history[split,r['dialogue'],r['index'],600 if cap==400 else cap]['f1']) for r in group]
                groups.append(dict(split=split,policy=policy,cap=cap,subset=subset,n=len(group),
                                   f1=100*mean(r['f1'] for r in group),mean_input=mean(r['input_tokens'] for r in group),
                                   evidence=100*mean(r['evidence_recall'] for r in annotated) if annotated else None,
                                   refusals=sum(r['refusal'] for r in group),
                                   correct_refusals=sum(r.get('adversarial_correct',0) for r in group),
                                   short_n=sum(r['short'] for r in group),literal=sum(r['literal'] for r in group),
                                   wins=sum(a>b for a,b in pairs),losses=sum(a<b for a,b in pairs)))
    return groups


def experiment(args):
    previous,facts,audit = (read_json(path) for path in (args.prior,args.facts,args.audit))
    plan,streams,samples = register(args,previous,facts)
    if args.prepare_only:
        return
    known = old_results(plan,previous,audit)
    by_source = {(row['dialogue'],row['id']):row['facts'] for row in facts['rows']}
    if len(by_source)!=len(facts['rows']):
        raise ValueError('The fact index repeats a source')
    reader = get_reader(args)
    encoder = get_encoder(args.encoder)
    fresh_rows = []
    for name,turns in streams.items():
        index = FactIndex(turns,{row['turn_id']:by_source[name,row['turn_id']] for row in turns
                                 if (name,row['turn_id']) in by_source},encoder)
        for case in plan['cases']:
            if case['dialogue']!=name:
                continue
            conditions = tuple(c for c in CONDITIONS if case['split']=='heldout' or c[0]=='atom_full')
            fresh_rows.extend(dict(case,**r) for r in pack(index,case['question'],len(turns),
                                                           reader.tokenizer,conditions))
        print('FULL_EVIDENCE_RETRIEVED',name,len(fresh_rows),flush=True)
    cached = {row['request_sha256']:row['answer'] for row in previous['rows']}
    requests = {}
    for row in fresh_rows:
        digest = sha256(row['message'].encode()).hexdigest()
        row['request_sha256'] = digest
        if digest not in cached:
            requests[digest] = row['message']
    replies = reader.generate_many(PROMPT,list(requests.values()),ANSWER_TOKENS,BATCH) if requests else []
    cached.update(zip(requests,replies,strict=True))
    qa,official = author_scorer()
    for row in fresh_rows:
        source = samples[row['dialogue']]['qa'][row['index']]
        item = qa(question=row['question'],category=row['category'],answer=source.get('answer'),
                  adversarial_answer=source.get('adversarial_answer'),evidence=source['evidence'])
        answer = cached[row['request_sha256']]
        reference,scores = official(answer,item,False)
        gold = set(row['evidence'])
        value = normalized(str(reference))
        short = row['category']==4 and 0<len(value.split())<=8
        context = row.pop('message').rsplit('\nTurn boundary:',1)[0]
        row.update(answer=answer,reference=reference,f1=scores['f1'],exact=scores['exact_match'],
                   evidence_recall=len(gold&set(row['sources']))/len(gold) if gold else 0,
                   refusal='not mentioned' in answer.casefold() or answer.strip().strip('.').casefold()=='unknown',
                   short=short,literal=short and (' '+value+' ') in (' '+normalized(context)+' '))
        if row['category']==5:
            row['adversarial_correct'] = scores['adversarial_correct']
    rows = known+fresh_rows
    if len(rows)!=len(plan['cases'])*len(CONDITIONS):
        raise ValueError('The full-evidence experiment omitted registered conditions')
    summary = summarize(rows)
    write_json(args.output/'results.json',dict(protocol=plan,summary=summary,rows=rows,generated=len(requests)))
    print([s for s in summary if s['subset'] in ('all','answerable')],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--facts',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    if not args.prepare_only and args.model_dir is None:
        parser.error('reading needs --model-dir')
    experiment(args)
