"""Compare temporal answer selection with fixed evidence and a three-witness oracle."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json, write_json
from associative_memory.fact_extraction import decode_fact_list
from associative_memory.live_memory import render_turn
from scripts.live_automatic_links_trial import get_reader,writer_input_size
from scripts.live_budget_sweep_audit import answer_flags,answer_mentions
from scripts.live_memory_trial import MODEL_REVISION,SHARD_HASHES,file_hash
from scripts.live_version_holdout_trial import ANSWER_TOKENS,BATCH,CAPS,PROMPT as DIRECT,reader_message
from scripts.memconflict_pool_audit import tokens,user_notes
from scripts.memconflict_revision_trial import DATA_SHA
from scripts.natural_update_trial import word_metrics


TIMELINE = (
    'Track the asked entity and attribute. Higher turns are later. For version questions list '
    'preceding then latest distinct values. For other questions list one answer. Ignore guesses '
    'and repeats. Return JSON with key facts: an array starting with the zero-based answer index, '
    'followed by the value strings. Use Unknown for unsupported values.'
)
RUNS = (
    'scnet-live-version-holdout','scnet-live-automatic-timed','scnet-live-atomic-facts',
    'scnet-live-memconflict-fusion','scnet-live-memconflict-fusion-control','scnet-live-memconflict-native',
)
POLICIES = ('history','atom_full')


def choose(reply):
    values = decode_fact_list(reply)
    if values is None or len(values) not in (2,3):
        return None
    selection,*answers = values
    if type(selection) is not int or not 0<=selection<len(answers):
        return None
    if not all(isinstance(x,str) and x.strip() for x in answers):
        return None
    return selection,[x.strip() for x in answers]


def captured_inputs(root, wanted):
    inputs = {}
    for name in RUNS:
        for path in (root/name).glob('*/receipts/*.json'):
            saved = read_json(path)
            record = saved['request']
            if record['model_revision']!=MODEL_REVISION:
                continue
            for message in record.get('questions',[record.get('question')]):
                if not isinstance(message,str):
                    continue
                digest = sha256(message.encode()).hexdigest()
                if digest in wanted:
                    inputs[digest] = message
    if inputs.keys()!=wanted:
        raise ValueError(f'{len(wanted-inputs.keys())} registered read prompts were not retained')
    return inputs


def oracle_cases(args, reference):
    if file_hash(args.data)!=DATA_SHA or reference['protocol']['data_sha256']!=DATA_SHA:
        raise ValueError('The oracle needs the same pinned MemConflict release')
    personas = set(reference['protocol']['personas'])
    histories = {}
    with args.data.open(encoding='utf-8') as file:
        for persona,line in enumerate(file):
            if persona in personas:
                histories[persona] = {note['id']:dict(turn_id=note['id'],seq=i,topic='',content=note['text'])
                                       for i,note in enumerate(user_notes(json.loads(line)),1)}
    rows = []
    for index,episode in enumerate(reference['protocol']['episodes']):
        notes = [histories[episode['persona']][s] for s in episode['witnesses']]
        if max(row['seq'] for row in notes)>episode['boundary']:
            raise ValueError('An oracle source is newer than its question boundary')
        context = '\n'.join(render_turn(row) for row in sorted(notes,key=lambda row:row['seq']))
        for question in episode['questions']:
            msg = reader_message(context,episode['boundary'],question['text'])
            rows.append(dict(episode=index,persona=episode['persona'],kind=question['kind'],
                             expected=question['expected'],alternatives=question['alternatives'],
                             sources=episode['witnesses'],message=msg))
    return rows


def digest(message):
    return sha256(message.encode()).hexdigest()


def reject_over_cap(size,cap,label):
    if size>cap:
        raise ValueError(f'{label} exceeds its frozen input budget: {size} > {cap}')


def measure_inputs(reader, test, oracle, prompts):
    for row in test:
        prompt = prompts[row['dataset']]
        control = writer_input_size(reader.tokenizer,prompt,row['message'])
        revised = writer_input_size(reader.tokenizer,TIMELINE,row['message'])
        if control!=row['old_input']:
            raise ValueError('The original read token count differs from its recorded value')
        reject_over_cap(revised,row['cap'],'The timeline reader')
        row['input_tokens'] = revised
    for row in oracle:
        old = writer_input_size(reader.tokenizer,DIRECT,row['message'])
        new = writer_input_size(reader.tokenizer,TIMELINE,row['message'])
        row.update(old_input=old,input_tokens=new,cap=600 if max(old,new)<=600 else 1400)
        reject_over_cap(max(old,new),row['cap'],'The oracle')


def annotate(row,reply,tokenizer):
    structured = choose(reply)
    which,values = structured if structured is not None else (None,[])
    answer = values[which] if values else 'Unknown'
    row.update(answer=answer,raw_answer=reply,picked=which,values=values,valid_format=structured is not None,
               output_tokens=len(tokenizer(reply,add_special_tokens=False).input_ids))
    if row.get('dataset')=='native':
        f1,exact = word_metrics(answer,row['expected'])
        row.update(f1=f1,correct=exact)
    else:
        row.update(answer_flags(answer,row['expected'],row['alternatives']))
        row['correct_value_listed'] = any(answer_mentions(tokens(value),row['expected']) for value in values)
        text = row['message'].rsplit('\nTurn boundary:',1)[0]
        row['value_present'] = answer_mentions(tokens(text),row['expected'])
    row['request_sha256'] = digest(row.pop('message'))


def summarize(test,oracle):
    results = []
    for dataset in ('latest','earlier','native'):
        for policy in POLICIES:
            for cap in CAPS:
                pool = [r for r in test if (r['dataset'],r['policy'],r['cap'])==(dataset,policy,cap)]
                subsets = [('all',pool)]
                if dataset=='latest':
                    subsets += [(kind,[r for r in pool if r['kind']==kind]) for kind in ('current','previous')]
                for subset,rows in subsets:
                    stat = dict(dataset=dataset,policy=policy,cap=cap,subset=subset,n=len(rows),
                                valid=sum(r['valid_format'] for r in rows),
                                old_correct=sum(r['old_correct'] for r in rows),correct=sum(r['correct'] for r in rows),
                                mean_old_input=mean(r['old_input'] for r in rows),mean_input=mean(r['input_tokens'] for r in rows),
                                mean_output=mean(r['output_tokens'] for r in rows))
                    if dataset=='native':
                        stat.update(old_f1=100*mean(r['old_f1'] for r in rows),f1=100*mean(r['f1'] for r in rows))
                    else:
                        stat.update(present=sum(r['value_present'] for r in rows),
                                    listed=sum(r['correct_value_listed'] for r in rows),
                                    listed_but_wrong=sum(r['correct_value_listed'] and not r['correct'] for r in rows))
                    results.append(stat)
    ceiling = []
    for kind in ('current','previous'):
        rows = [r for r in oracle if r['kind']==kind]
        ceiling.append(dict(kind=kind,n=len(rows),old_correct=sum(r['old_correct'] for r in rows),
                            correct=sum(r['correct'] for r in rows),valid=sum(r['valid_format'] for r in rows),
                            present=sum(r['value_present'] for r in rows),listed=sum(r['correct_value_listed'] for r in rows),
                            mean_input=mean(r['input_tokens'] for r in rows)))
    return results,ceiling


def experiment(args):
    source,reference = read_json(args.source),read_json(args.reference)
    config = source['protocol']
    if (config['reference_sha256']!=file_hash(args.reference) or config['data_sha256']!=DATA_SHA
            or config['model_revision']!=MODEL_REVISION or config['model_weights']!=list(SHARD_HASHES)
            or config['batch_size']!=BATCH or config['answer_tokens']!=ANSWER_TOKENS or config['caps']!=list(CAPS)):
        raise ValueError('The evidence controls do not match the writer and reader settings')
    base = [row for row in source['rows'] if row['policy'] in POLICIES]
    keys = {(r['dataset'],r['key'],r['cap'],r['policy']) for r in base}
    if len(base)!=560 or len(keys)!=len(base):
        raise ValueError('Expected every historical and supplied question under both fixed evidence policies')
    inputs = captured_inputs(args.receipts,{r['request_sha256'] for r in base})
    rows = [dict(r,message=inputs[r['request_sha256']],old_input=r['input_tokens'],old_answer=r['answer'],
                 old_correct=r['correct'],old_f1=r.get('f1')) for r in base]
    oracle = oracle_cases(args,reference)
    plan = dict(code_sha256=file_hash(Path(__file__)),source_sha256=file_hash(args.source),
                reference_sha256=file_hash(args.reference),data_sha256=DATA_SHA,weights=list(SHARD_HASHES),
                model_revision=MODEL_REVISION,batch_size=BATCH,answer_tokens=ANSWER_TOKENS,
                caps=list(CAPS),policies=list(POLICIES),prompt=TIMELINE,
                reference_prompt=config['read_prompts'],fixed_requests=sorted(inputs),
                oracle_requests=[digest(r['message']) for r in oracle],
                scope='Evidence and order are frozen before scoring. The reader lists two distinct successive '
                      'values and selects an answer index, or lists a direct answer. Separate witness-only '
                      'oracle checks include the three labeled original source messages.')
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output/'protocol.json'
    if path.is_file() and read_json(path)!=plan:
        raise ValueError('The timeline reader registration changed')
    write_json(path,plan)
    reader = get_reader(args)
    prompts = {name:config['read_prompts']['native' if name=='native' else 'synthetic']
               for name in ('latest','earlier','native')}
    measure_inputs(reader,rows,oracle,prompts)
    print('TIMELINE_REGISTERED',len(rows),'fixed comparisons',len(oracle),'oracle questions',flush=True)
    previous = reader.generate_many(DIRECT,[r['message'] for r in oracle],ANSWER_TOKENS,BATCH)
    for row,reply in zip(oracle,previous,strict=True):
        row.update(old_answer=reply,old_correct=answer_flags(reply,row['expected'],row['alternatives'])['correct'])
    all_rows = rows+oracle
    predictions = reader.generate_many(TIMELINE,[r['message'] for r in all_rows],ANSWER_TOKENS,BATCH)
    for row,reply in zip(all_rows,predictions,strict=True):
        annotate(row,reply,reader.tokenizer)
    summary,ceiling = summarize(rows,oracle)
    write_json(args.output/'results.json',dict(protocol=plan,summary=summary,oracle_summary=ceiling,rows=rows,oracle=oracle))
    print(summary,ceiling,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--receipts',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    experiment(parser.parse_args())
