"""Test whether an attribute-focused query earns its tokens under a total read budget."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json,write_json
from associative_memory.fact_extraction import decode_fact_list
from associative_memory.fact_retrieval import FactIndex,RANK_OFFSET
from scripts.confirmed_history_trial import EMBED_SHA,get_encoder
from scripts.live_atomic_fact_read import freeze_cases,load_streams
from scripts.live_automatic_links_trial import get_reader,writer_input_size
from scripts.live_budget_sweep_audit import answer_flags,answer_mentions
from scripts.live_memory_trial import MODEL_REVISION,SHARD_HASHES,file_hash
from scripts.live_version_holdout_trial import ANSWER_TOKENS,BATCH,CANDIDATES,CAPS,reader_message
from scripts.memconflict_pool_audit import tokens
from scripts.memconflict_revision_trial import DATA_SHA
from scripts.natural_update_trial import word_metrics


REWRITE = (
    'Create a short memory search phrase naming the entity and attribute asked about. Keep '
    'identifying nouns and constraints. Drop wording about newest versus previous versions. '
    'Return JSON with key facts containing one phrase. Do not answer the question.'
)
REWRITE_OUTPUT = 32


def read_rewrite(reply,question):
    values = decode_fact_list(reply)
    if values is None:
        try:
            record = json.loads(reply)
        except (TypeError, ValueError):
            return question
        if isinstance(record, dict) and set(record) == {'memory_search_phrase'}:
            values = [record['memory_search_phrase']]
    if values is None or len(values)!=1 or not isinstance(values[0],str):
        return question
    phrase = values[0].strip()
    return phrase if phrase and len(phrase)<=300 else question


def register(args, baseline, facts, cases):
    protocol = baseline['protocol']
    pins = dict(data_sha256=file_hash(args.data),facts_sha256=file_hash(args.facts),
                reference_sha256=file_hash(args.reference),native_sha256=file_hash(args.native),
                encoder_code_sha256=file_hash(args.encoder),model_revision=MODEL_REVISION,
                model_weights=list(SHARD_HASHES),batch_size=BATCH,answer_tokens=ANSWER_TOKENS)
    if (any(protocol.get(k)!=v for k,v in pins.items()) or pins['data_sha256']!=DATA_SHA
            or facts['protocol']['data_sha256']!=DATA_SHA):
        raise ValueError('The saved rank fusion baseline differs from the new reader environment')
    if cases!=protocol['cases']:
        raise ValueError('A registered benchmark question changed')
    plan = dict(**pins,code_sha256=file_hash(Path(__file__)),
                index_sha256=file_hash(Path('associative_memory/fact_retrieval.py')),
                baseline_sha256=file_hash(args.baseline),rewrite_prompt=REWRITE,rewrite_output=REWRITE_OUTPUT,
                read_prompts=protocol['read_prompts'],encoder_sha256=EMBED_SHA,rank_offset=RANK_OFFSET,
                caps=list(CAPS),cases=cases,
                scope='Rewrite only the question without seeing memory or labels. Fuse the original and '
                      'attribute queries, read complete source turns with the original answer prompt. '
                      'Every cap includes the full rewrite request and the full answer request.')
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output/'protocol.json'
    if path.is_file() and read_json(path)!=plan:
        raise ValueError('The registered attribute search trial changed')
    write_json(path,plan)
    return plan


def pack(index,case,prompt,tokenizer,phrase,rewrite_tokens):
    question,boundary = case['question'],case['boundary']

    @lru_cache(maxsize=1024)
    def read_cost(context):
        return writer_input_size(tokenizer,prompt,reader_message(context,boundary,question))

    rows = []
    for cap in CAPS:
        remaining = cap-rewrite_tokens
        retrieved = index.recall(question,boundary=boundary,policy='fusion',candidate_limit=CANDIDATES,
                                 attribute_query=phrase,context_fits=lambda text:read_cost(text)<=remaining)
        context = retrieved['context']
        cost = read_cost(context)
        if cost>remaining or any(index.by_id[s]['seq']>boundary for s in retrieved['sources']):
            raise ValueError('The rewritten retrieval exceeds its input or time boundary')
        rows.append(dict(case,cap=cap,rewrite=phrase,rewrite_input=rewrite_tokens,reader_input=cost,
                         total_input=rewrite_tokens+cost,sources=retrieved['sources'],
                         witness=case.get('witness') in retrieved['sources'],
                         value_visible=answer_mentions(tokens(context),case['expected']),
                         message=reader_message(context,boundary,question)))
    return rows


def score_rows(rows,baseline,reader,prompts):
    cached = {}
    for row in baseline['rows']:
        kind = 'native' if row['dataset']=='native' else 'synthetic'
        cached.setdefault((kind,row['request_sha256']),row['answer'])
    generated = {}
    for kind,prompt in prompts.items():
        requests = {}
        for row in rows:
            if ('native' if row['dataset']=='native' else 'synthetic')!=kind:
                continue
            digest = sha256(row['message'].encode()).hexdigest()
            row['request_sha256'] = digest
            if (kind,digest) not in cached:
                requests[digest] = row['message']
        replies = reader.generate_many(prompt,list(requests.values()),ANSWER_TOKENS,BATCH)
        cached.update(zip(((kind,h) for h in requests),replies,strict=True))
        generated[kind] = len(requests)
    base = {(r['dataset'],r['key'],r['cap'],r['policy']):r for r in baseline['rows']}
    for row in rows:
        kind = 'native' if row['dataset']=='native' else 'synthetic'
        reply = cached[kind,row['request_sha256']]
        if kind=='native':
            f1,exact = word_metrics(reply,row['expected'])
            row.update(answer=reply,f1=f1,correct=exact)
        else:
            row.update(answer=reply,**answer_flags(reply,row['expected'],row['alternatives']))
        row['controls'] = {policy: {k:old[k] for k in ('correct','input_tokens','value_visible')}
                           for policy in ('history','atom_full','fusion')
                           for old in [base[row['dataset'],row['key'],row['cap'],policy]]}
        if kind=='native':
            for policy,control in row['controls'].items():
                control['f1'] = base[row['dataset'],row['key'],row['cap'],policy]['f1']
        del row['message']
    return generated


def summarize(rows):
    groups = []
    for dataset in ('latest','earlier','native'):
        for cap in CAPS:
            all_rows = [r for r in rows if (r['dataset'],r['cap'])==(dataset,cap)]
            subsets = [('all',all_rows)]
            if dataset=='latest':
                subsets.extend((kind,[r for r in all_rows if r['kind']==kind]) for kind in ('current','previous'))
            for kind,group in subsets:
                metric = 'f1' if dataset=='native' else 'correct'
                scale = 100 if dataset=='native' else 1
                total = lambda values: scale*(mean(values) if dataset=='native' else sum(values))
                groups.append(dict(dataset=dataset,cap=cap,kind=kind,n=len(group),
                                   score=total([r[metric] for r in group]),
                                   controls={p:total([r['controls'][p][metric] for r in group])
                                             for p in ('history','atom_full','fusion')},
                                   mean_total_input=mean(r['total_input'] for r in group),
                                   mean_rewrite_input=mean(r['rewrite_input'] for r in group),
                                   value_visible=sum(r['value_visible'] for r in group),
                                   fusion_value_visible=sum(r['controls']['fusion']['value_visible'] for r in group)))
    return groups


def experiment(args):
    baseline, reference, native, facts = (read_json(path) for path in
                                          (args.baseline,args.reference,args.native,args.facts))
    streams = load_streams(args.data,facts['protocol']['limits'])
    cases = freeze_cases(reference,native,streams)
    plan = register(args,baseline,facts,cases)
    reader = get_reader(args)
    questions = list(dict.fromkeys(r['question'] for r in cases))
    replies = reader.generate_many(REWRITE,questions,REWRITE_OUTPUT,BATCH)
    rewrites = {q:dict(raw=answer,query=read_rewrite(answer,q),
                       input_tokens=writer_input_size(reader.tokenizer,REWRITE,q))
                for q,answer in zip(questions,replies,strict=True)}
    n_changed = sum(q!=r['query'] for q,r in rewrites.items())
    print('ATTRIBUTE_QUERIES',len(rewrites),'changed',n_changed,flush=True)
    if not n_changed:
        raise ValueError('No question produced a different search query')
    extracted = {(r['persona'],r['id']):r['facts'] for r in facts['rows'] if r['facts']}
    encoder = get_encoder(args.encoder)
    rows = []
    for persona,notes in streams.items():
        turns = [dict(turn_id=note['id'],seq=i,topic='',content=note['text']) for i,note in enumerate(notes,1)]
        known = {turn['turn_id']:extracted[persona,turn['turn_id']] for turn in turns
                 if (persona,turn['turn_id']) in extracted}
        index = FactIndex(turns,known,encoder)
        for case in cases:
            if case['persona']!=persona:
                continue
            rewrite = rewrites[case['question']]
            prompt = plan['read_prompts']['native' if case['dataset']=='native' else 'synthetic']
            rows.extend(pack(index,case,prompt,reader.tokenizer,rewrite['query'],rewrite['input_tokens']))
        print('ATTRIBUTE_RETRIEVED',persona,len(rows),flush=True)
    if len(rows)!=len(cases)*len(CAPS):
        raise ValueError('The comparison does not cover the registered questions')
    generated = score_rows(rows,baseline,reader,plan['read_prompts'])
    summary = summarize(rows)
    write_json(args.output/'results.json',dict(protocol=plan,summary=summary,rewrites=rewrites,rows=rows,
                                             generated=generated))
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--facts',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--native',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    experiment(parser.parse_args())
