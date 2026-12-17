"""Evaluate atomic fact retrieval and version links on the frozen causal questions."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json, write_json
from associative_memory.fact_retrieval import FactIndex, RANK_OFFSET
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_automatic_links_trial import evaluation_entries, get_reader, writer_input_size
from scripts.live_budget_sweep_audit import answer_flags, answer_mentions
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_version_holdout_trial import ANSWER_TOKENS, BATCH, CANDIDATES, CAPS, PROMPT, reader_message
from scripts.memconflict_pool_audit import tokens, user_notes
from scripts.memconflict_revision_trial import DATA_SHA
from scripts.natural_update_trial import word_metrics


POLICIES = ('history','atom','linked_atom')


def read_inputs(args):
    writer, reference, timed, native = (read_json(path) for path in
                                         (args.facts,args.reference,args.timed,args.native))
    data_hash, ref_hash = file_hash(args.data),file_hash(args.reference)
    if (data_hash!=DATA_SHA or writer['protocol']['data_sha256']!=DATA_SHA
            or writer['protocol']['reference_sha256']!=ref_hash or timed['protocol']['reference_sha256']!=ref_hash
            or native['links_sha256']!=file_hash(args.timed)
            or timed['protocol']['limits']!=writer['protocol']['limits']):
        raise ValueError('The atomic facts and read benchmarks do not share the frozen timeline')
    reader_profiles = [reference['protocol'],timed['protocol'],native['protocol']]
    if (any(p['model_revision']!=MODEL_REVISION for p in reader_profiles)
            or any(p.get('model_weights',p.get('weights'))!=list(SHARD_HASHES) for p in reader_profiles)
            or any(p.get('read_batch_size',p.get('batch_size'))!=BATCH for p in reader_profiles)
            or any(p.get('read_answer_tokens',p.get('answer_tokens'))!=ANSWER_TOKENS for p in reader_profiles)
            or reference['protocol']['prompt']!=PROMPT or timed['protocol']['read_prompt']!=PROMPT):
        raise ValueError('The cached comparisons use a different reader')
    return writer,reference,timed,native


def load_streams(data, limits):
    with data.open(encoding='utf-8') as source:
        return {i:list(user_notes(json.loads(line)))[:limits[str(i)]]
                for i,line in enumerate(source) if str(i) in limits}


def freeze_cases(reference, native, streams):
    cases = []
    for index,entry in evaluation_entries(reference,streams,True):
        original,middle,latest = entry['witnesses']
        for q in entry['questions']:
            kind = q['kind']
            dataset = 'latest' if kind in ('current','previous') else 'earlier'
            wanted = {'current':latest,'previous':middle,'original':original,'as_of':middle}[kind]
            cases.append(dict(dataset=dataset,key=f'{index}:{kind}',persona=entry['persona'],kind=kind,
                              question=q['text'],boundary=q.get('as_of',entry['boundary']),
                              expected=q['expected'],alternatives=q['alternatives'],witness=wanted))
    for i,row in enumerate(native['protocol']['cases']):
        cases.append(dict(dataset='native',key=str(i),persona=row['persona'],kind=row['kind'],
                          question=row['question'],boundary=row['boundary'],expected=row['reference']))
    return cases


def recall(index, case, tokenizer, prompt, policies=POLICIES):
    boundary = case['boundary']
    question = case['question']

    @lru_cache(maxsize=1024)
    def count(context):
        return writer_input_size(tokenizer,prompt,reader_message(context,boundary,question))

    predicted = []
    for cap in CAPS:
        for policy in policies:
            found = index.recall(question,boundary=boundary,policy=policy,candidate_limit=CANDIDATES,
                                 context_fits=lambda context:count(context)<=cap)
            context = found['context']
            input_tokens = count(context)
            sources = found['sources']
            if input_tokens>cap or any(index.by_id[s]['seq']>boundary for s in sources):
                raise ValueError('A packed input crossed its budget or time boundary')
            predicted.append(dict(case,cap=cap,policy=policy,input_tokens=input_tokens,sources=sources,
                                  witness=case.get('witness') in sources,
                                  value_visible=answer_mentions(tokens(context),case['expected']),
                                  message=reader_message(context,boundary,question)))
    return predicted


def readout(reader, rows, prompts, reference, timed, native, previous=None):
    cached = {}
    for row in reference['rows']:
        digest = row.get('message_sha256')
        if digest is None:
            digest = sha256(row['message'].encode()).hexdigest()
        cached.setdefault(('synthetic',digest),row['answer'])
    for row in timed['rows']:
        cached.setdefault(('synthetic',row['history_message_sha256']),row['history_answer'])
        cached.setdefault(('synthetic',row['message_sha256']),row['answer'])
    for row in native['rows']:
        cached.setdefault(('native',row['request_sha256']),row['answer'])
    if previous is not None:
        for row in previous['rows']:
            kind = 'native' if row['dataset']=='native' else 'synthetic'
            cached.setdefault((kind,row['request_sha256']),row['answer'])
    for row in rows:
        row['request_sha256'] = sha256(row['message'].encode()).hexdigest()
    generated = {}
    for kind,prompt in prompts.items():
        requests = {row['request_sha256']:row['message'] for row in rows
                    if ('native' if row['dataset']=='native' else 'synthetic')==kind
                    and (kind,row['request_sha256']) not in cached}
        replies = reader.generate_many(prompt,list(requests.values()),ANSWER_TOKENS,BATCH) if requests else []
        cached.update(zip(((kind,h) for h in requests),replies,strict=True))
        generated[kind] = len(requests)
    for row in rows:
        kind = 'native' if row['dataset']=='native' else 'synthetic'
        reply = cached[kind,row['request_sha256']]
        del row['message']
        if kind=='native':
            f1,exact = word_metrics(reply,row['expected'])
            row.update(answer=reply,f1=f1,correct=exact)
        else:
            row.update(answer=reply,**answer_flags(reply,row['expected'],row['alternatives']))
    return generated


def summarize(rows,policies=POLICIES):
    groups = []
    by_key = {(r['dataset'],r['key'],r['cap']):r for r in rows if r['policy']=='history'}
    for dataset in ('latest','earlier','native'):
        for cap in CAPS:
            for policy in policies:
                group = [r for r in rows if (r['dataset'],r['cap'],r['policy'])==(dataset,cap,policy)]
                group_summary = dict(dataset=dataset,cap=cap,policy=policy,n=len(group),
                                     correct=sum(r['correct'] for r in group),
                                     mean_input=mean(r['input_tokens'] for r in group),
                                     unknown=sum(r['answer'].strip().strip('.').casefold()=='unknown' for r in group))
                if dataset=='native':
                    group_summary['word_f1'] = 100*mean(r['f1'] for r in group)
                    pairs = [(r['f1'],by_key[dataset,r['key'],cap]['f1']) for r in group]
                else:
                    group_summary['witness'] = sum(r['witness'] for r in group)
                    group_summary['value_visible'] = sum(r['value_visible'] for r in group)
                    pairs = [(r['correct'],by_key[dataset,r['key'],cap]['correct']) for r in group]
                group_summary.update(wins=sum(new>old for new,old in pairs),losses=sum(new<old for new,old in pairs))
                groups.append(group_summary)
    return groups


def experiment(args):
    writer,reference,timed,native = read_inputs(args)
    streams = load_streams(args.data,writer['protocol']['limits'])
    cases = freeze_cases(reference,native,streams)
    prompts = dict(synthetic=PROMPT,native=native['protocol']['reader_prompt'])
    plan = dict(code_sha256=file_hash(Path(__file__)),
                index_sha256=file_hash(Path('associative_memory/fact_retrieval.py')),
                facts_sha256=file_hash(args.facts),reference_sha256=file_hash(args.reference),
                timed_sha256=file_hash(args.timed),native_sha256=file_hash(args.native),
                data_sha256=DATA_SHA,encoder_sha256=EMBED_SHA,encoder_code_sha256=file_hash(args.encoder),
                model_revision=MODEL_REVISION,model_weights=list(SHARD_HASHES),precision='BF16',
                read_prompts=prompts,batch_size=BATCH,answer_tokens=ANSWER_TOKENS,
                caps=list(CAPS),policies=list(POLICIES),candidate_limit=CANDIDATES,cases=cases,
                scope='Reuse the latest, earlier-boundary, and supplied MemConflict questions. Compare archived '
                      'turns, grounded fact excerpts, and excerpts linked by the same normalized attribute. '
                      'No reads or links cross the case boundary. The complete chat shares a fixed token cap.')
    previous = None
    if args.previous_atomic is not None:
        previous = read_json(args.previous_atomic)
        keys = ('reference_sha256','timed_sha256','native_sha256','data_sha256','model_revision','model_weights',
                'read_prompts','batch_size','answer_tokens','caps','cases')
        if any(previous['protocol'].get(key)!=plan[key] for key in keys):
            raise ValueError('The previous atomic result uses a different read protocol')
        plan['previous_atomic_sha256'] = file_hash(args.previous_atomic)
    policies = POLICIES
    pending = POLICIES
    fixed = []
    extra = 'fusion' if args.fusion_only else args.extra_policy
    if extra is not None:
        if previous is None or previous['protocol']['facts_sha256']!=plan['facts_sha256']:
            raise ValueError('An added retrieval policy needs prior answers from the same facts')
        original = tuple(previous['protocol']['policies'])
        if 'history' not in original or extra in original:
            raise ValueError('The prior run needs the ordinary baseline and an untested policy')
        policies = (*original,extra)
        pending = (extra,)
        plan['policies'] = list(policies)
        if 'fusion' in policies:
            plan['fusion_rank_offset'] = RANK_OFFSET
        fixed = previous['rows']
        expected = {(r['dataset'],r['key'],cap,policy) for r in cases for cap in CAPS for policy in original}
        keys = {(r['dataset'],r['key'],r['cap'],r['policy']) for r in fixed}
        if keys!=expected or len(fixed)!=len(expected) or any(r['input_tokens']>r['cap'] for r in fixed):
            raise ValueError('The pinned controls are missing a registered case')
    args.output.mkdir(parents=True,exist_ok=True)
    registered = args.output/'read_protocol.json'
    if registered.is_file() and read_json(registered)!=plan:
        raise ValueError('The atomic reader registration changed')
    write_json(registered,plan)
    facts = {(row['persona'],row['id']):row for row in writer['rows'] if row['facts']}
    if len(facts)!=sum(bool(row['facts']) for row in writer['rows']):
        raise ValueError('A writer source was repeated')
    reader = get_reader(args)
    encoder = get_encoder(args.encoder)
    rows = []
    chains = []
    for persona,notes in streams.items():
        turns = [dict(turn_id=note['id'],seq=i,topic='',content=note['text'])
                 for i,note in enumerate(notes,1)]
        claims = {}
        for turn in turns:
            key = (persona,turn['turn_id'])
            if key in facts:
                item = facts[key]
                if item['seq']!=turn['seq']:
                    raise ValueError('A fact is attached to the wrong turn')
                claims[turn['turn_id']] = item['facts']
        index = FactIndex(turns,claims,encoder)
        keys = Counter(f.key for f in index.facts)
        by_key = {}
        for fact in index.facts:
            by_key.setdefault(fact.key,set()).add(fact.value)
        chains.append(dict(persona=persona,facts=len(index.facts),attributes=len(keys),
                           changing_attributes=sum(len(values)>1 for values in by_key.values())))
        for case in cases:
            if case['persona']==persona:
                prompt = prompts['native' if case['dataset']=='native' else 'synthetic']
                rows.extend(recall(index,case,reader.tokenizer,prompt,pending))
        print('ATOMIC_RETRIEVED',persona,len(rows),chains[-1],flush=True)
    if len(rows)!=len(cases)*len(CAPS)*len(pending):
        raise ValueError('The result does not cover the frozen questions and policies')
    generated = readout(reader,rows,prompts,reference,timed,native,previous)
    rows = fixed+rows
    groups = summarize(rows,policies)
    write_json(args.output/'read_results.json',dict(protocol=plan,rows=rows,summary=groups,
                                                   write_summary=writer['summary'],chains=chains,generated=generated))
    print(groups,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--facts',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--timed',type=Path,required=True)
    parser.add_argument('--native',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--previous-atomic',type=Path,help='Reuse answers for unchanged inputs from an earlier atomic run')
    additions = parser.add_mutually_exclusive_group()
    additions.add_argument('--fusion-only',action='store_true',help='Compare fused retrieval against frozen atomic controls')
    additions.add_argument('--extra-policy',choices=('atom_full',),help='Add a read policy to a completed comparison')
    experiment(parser.parse_args())
