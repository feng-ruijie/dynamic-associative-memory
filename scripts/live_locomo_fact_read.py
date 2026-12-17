"""Evaluate source-grounded facts across five other LoCoMo dialogues."""
import argparse
from functools import lru_cache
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
from scripts.live_automatic_links_trial import get_reader, writer_input_size
from scripts.live_locomo_fact_write import DATA_SHA, DIALOGUES, turns_for
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_version_holdout_trial import ANSWER_TOKENS, BATCH, CANDIDATES, reader_message


SEED = 2026121075
PER_CATEGORY = 5
CONDITIONS = (('history',600),('history',1400),('atom',400),('atom',600),('atom',1400),
              ('linked_atom',600),('linked_atom',1400))
PROMPT = (
    'Use the dialogue evidence to answer. Match the speaker and date, including the earlier time if asked. '
    'Give only the shortest supported answer. If the answer is absent or the premise is unsupported, '
    'answer "Not mentioned in the conversation."'
)


def registration(args, writer):
    if (file_hash(SOURCE)!=DATA_SHA or writer['data_sha256']!=DATA_SHA or writer['dialogues']!=list(DIALOGUES)
            or writer['writer_revision']!=MODEL_REVISION or writer['writer_weights']!=list(SHARD_HASHES)):
        raise ValueError('This readout must use the registered LoCoMo source and writer')
    samples = {sample['sample_id']:sample for sample in read_json(SOURCE)}
    queries, checkpoints, streams = [], [], {}
    for name in DIALOGUES:
        sample = samples[name]
        turns = turns_for(sample)
        streams[name] = turns
        position = {row['turn_id']:row['seq'] for row in turns}
        for category in range(1,6):
            pool = {}
            for i,item in enumerate(sample['qa']):
                question = item['question']
                if item['category']==category and (category==5 or item.get('answer') is not None):
                    pool.setdefault(question.strip().casefold(),i)
            rng = Random(f'{SEED}:{name}:{category}')
            for index in sorted(rng.sample(list(pool.values()),PER_CATEGORY)):
                item = sample['qa'][index]
                queries.append(dict(dialogue=name,index=index,category=category,question=item['question'],
                                    evidence=[s for s in item.get('evidence',[]) if s in position]))
        formatted = [' '+normalized(row['content'])+' ' for row in turns]
        eligible = []
        for i,item in enumerate(sample['qa']):
            gold = item.get('evidence',[])
            value = normalized(str(item['answer'])) if item.get('answer') is not None else ''
            if item['category']!=4 or not value or len(value.split())>8 or not gold or not set(gold)<=position.keys():
                continue
            first,last = min(position[s] for s in gold),max(position[s] for s in gold)
            phrase = ' '+value+' '
            if (first>10 and any(phrase in formatted[position[s]-1] for s in gold)
                    and all(phrase not in prior for prior in formatted[:first-1])):
                eligible.append(dict(dialogue=name,index=i,question=item['question'],evidence=gold,
                                     before=first-1,after=last))
        checkpoints.extend(Random(f'{SEED}:{name}:prefix').sample(eligible,min(2,len(eligible))))
    plan = dict(code_sha256=file_hash(Path(__file__)),
                index_sha256=file_hash(Path('associative_memory/fact_retrieval.py')),
                data_sha256=DATA_SHA,write_protocol_sha256=file_hash(args.write_protocol),
                reader_revision=MODEL_REVISION,reader_weights=list(SHARD_HASHES),
                batch_size=BATCH,answer_tokens=ANSWER_TOKENS,encoder_sha256=EMBED_SHA,
                encoder_code_sha256=file_hash(args.encoder),prompt=PROMPT,seed=SEED,
                conditions=[list(item) for item in CONDITIONS],queries=queries,checkpoints=checkpoints,
                scorer_sha256=HASHES['utils.py'],
                scope='Five fixed questions from each category in each of five additional LoCoMo dialogues. '
                      'Compare whole archived turns, grounded facts, and linked versions under full-chat caps. '
                      'Use pinned author word overlap and conventional refusal scoring for category five. '
                      'Score original questions at the full history; separately audit causal evidence exposure.')
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output/'protocol.json'
    if path.is_file() and read_json(path)!=plan:
        raise ValueError('The frozen LoCoMo comparison changed')
    write_json(path,plan)
    print('LOCOMO_READ_REGISTERED',len(queries),'questions',len(checkpoints),'prefix pairs',flush=True)
    return plan,streams,samples


def pack(index, question, boundary, tokenizer, conditions):
    @lru_cache(maxsize=1024)
    def count(text):
        return writer_input_size(tokenizer,PROMPT,reader_message(text,boundary,question))

    records = []
    for policy,cap in conditions:
        found = index.recall(question,boundary=boundary,policy=policy,candidate_limit=CANDIDATES,
                             context_fits=lambda text:count(text)<=cap)
        size = count(found['context'])
        if size>cap or any(index.by_id[s]['seq']>boundary for s in found['sources']):
            raise ValueError('The output violates its context or time boundary')
        records.append(dict(policy=policy,cap=cap,input_tokens=size,sources=found['sources'],
                            message=reader_message(found['context'],boundary,question)))
    return records


def summarize(rows,conditions):
    summary = []
    for policy,cap in conditions:
        for subset in ('all','answerable',1,2,3,4,5):
            group = [r for r in rows if (r['policy'],r['cap'])==(policy,cap)
                     and (subset=='all' or subset=='answerable' and r['category']!=5 or subset==r['category'])]
            annotated = [r for r in group if r['evidence'] and r['category']!=5]
            declines = sum(r.get('adversarial_correct',0) for r in group)
            summary.append(dict(policy=policy,cap=cap,subset=subset,n=len(group),
                                f1=100*mean(r['f1'] for r in group),mean_input=mean(r['input_tokens'] for r in group),
                                evidence_recall=100*mean(r['evidence_recall'] for r in annotated) if annotated else None,
                                adversarial_correct=declines))
    return summary


def frozen_control(args, plan):
    if args.plain_cache is None:
        return None
    control = read_json(args.plain_cache)
    recorded = control['protocol']
    if (recorded.keys()!=plan.keys() or any(recorded[k]!=v for k,v in plan.items() if k!='code_sha256')
            or control['facts_sha256'] is not None):
        raise ValueError('The cached baseline uses a different read protocol')
    expected = {(row['dialogue'],row['index'],cap) for row in plan['queries']
                for policy,cap in CONDITIONS if policy=='history'}
    actual = {(r['dialogue'],r['index'],r['cap']) for r in control['rows']}
    if (actual!=expected or len(control['rows'])!=len(expected)
            or any(r['policy']!='history' or r['input_tokens']>r['cap'] for r in control['rows'])):
        raise ValueError('The cached baseline did not cover the registered ordinary comparisons')
    return control


def experiment(args):
    writer = read_json(args.write_protocol)
    plan,streams,samples = registration(args,writer)
    if args.prepare_only:
        return
    facts,writer_summary = {},None
    conditions = tuple(pair for pair in CONDITIONS if pair[0]=='history')
    if args.facts is not None:
        produced = read_json(args.facts)
        if produced['protocol']!=writer:
            raise ValueError('The facts differ from the registered writer')
        facts = {(r['dialogue'],r['id']):r['facts'] for r in produced['rows']}
        if len(facts)!=len(produced['rows']):
            raise ValueError('A source turn was extracted twice')
        writer_summary = produced['summary']
        conditions = CONDITIONS
    control = frozen_control(args,plan)
    if control is not None and args.facts is None:
        raise ValueError('A frozen baseline is useful when comparing fact retrieval')
    remaining = tuple(pair for pair in conditions if control is None or pair[0]!='history')
    reader = get_reader(args)
    encoder = get_encoder(args.encoder)
    rows,checkpoints = [],[]
    for name,turns in streams.items():
        index = FactIndex(turns,{r['turn_id']:facts[name,r['turn_id']] for r in turns
                                 if (name,r['turn_id']) in facts},encoder)
        for case in plan['queries']:
            if case['dialogue']==name:
                rows.extend(dict(case,**output) for output in pack(index,case['question'],len(turns),
                                                                   reader.tokenizer,remaining))
        for case in plan['checkpoints']:
            if case['dialogue']!=name:
                continue
            checks = [c for c in remaining if c[1]==600]
            for phase in ('before','after'):
                for output in pack(index,case['question'],case[phase],reader.tokenizer,checks):
                    output.pop('message')
                    hits = len(set(case['evidence'])&set(output['sources']))
                    if phase=='before' and hits:
                        raise ValueError('A pre-update request retrieved future evidence')
                    checkpoints.append(dict(dialogue=name,index=case['index'],phase=phase,
                                            boundary=case[phase],evidence_hits=hits,**output))
        print('LOCOMO_RETRIEVED',name,len(rows),flush=True)
    cached = {}
    if control is not None:
        cached = {r['request_sha256']:r['answer'] for r in control['rows']}
    requests = {}
    for row in rows:
        digest = sha256(row['message'].encode()).hexdigest()
        row['request_sha256'] = digest
        if digest not in cached:
            requests[digest] = row['message']
    output = reader.generate_many(PROMPT,list(requests.values()),ANSWER_TOKENS,BATCH) if requests else []
    cached.update(zip(requests,output,strict=True))
    qa,official = author_scorer()
    for row in rows:
        reply = cached[row['request_sha256']]
        source = samples[row['dialogue']]['qa'][row['index']]
        label = qa(question=row['question'],category=row['category'],answer=source.get('answer'),
                   adversarial_answer=source.get('adversarial_answer'),evidence=source['evidence'])
        reference,scores = official(reply,label,False)
        gold = set(row['evidence'])
        row.update(answer=reply,reference=reference,f1=scores['f1'],exact=scores['exact_match'],
                   evidence_recall=len(gold&set(row['sources']))/len(gold) if gold else 0.0)
        if row['category']==5:
            row['adversarial_correct'] = scores['adversarial_correct']
        del row['message']
    if control is not None:
        rows = control['rows']+rows
        checkpoints = control['checkpoints']+checkpoints
    summary = summarize(rows,conditions)
    write_json(args.output/'results.json',
               dict(protocol=plan,facts_sha256=file_hash(args.facts) if args.facts else None,
                    writer=writer_summary,summary=summary,checkpoints=checkpoints,rows=rows,
                    plain_cache_sha256=file_hash(args.plain_cache) if args.plain_cache else None,
                    generated=len(requests)))
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-protocol',type=Path,required=True)
    parser.add_argument('--facts',type=Path)
    parser.add_argument('--plain-cache',type=Path)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    if not args.prepare_only and args.model_dir is None:
        parser.error('reading needs --model-dir')
    experiment(args)
