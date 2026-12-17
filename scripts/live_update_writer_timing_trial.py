"""Check whether giving the writer a real turn order helps it pick the predecessor."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import mean

from associative_memory.cli import read_json, write_json
from associative_memory.revision_write import validate_match
from scripts.live_automatic_links_trial import JUDGE, JUDGE_BATCH, JUDGE_OUTPUT, get_reader
from scripts.live_budget_sweep_audit import answer_mentions
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.memconflict_pool_audit import tokens, user_notes
from scripts.memconflict_revision_trial import DATA_SHA


SEED = 2026121042
PROMPT = JUDGE.replace(
    'choose the clearest one for which an earlier statement is supplied.',
    'choose the clearest. For that attribute, use the highest earlier turn number with a valid old value.',
)


def input_size(tokenizer, prompt, message):
    chat = [dict(role='system',content=prompt),dict(role='user',content=message)]
    return len(tokenizer.apply_chat_template(chat,tokenize=True,add_generation_prompt=True,
                                             enable_thinking=False,return_dict=True)['input_ids'])


def experiment(args):
    earlier = read_json(args.reference)
    prepared = read_json(args.candidates)
    if file_hash(args.data)!=DATA_SHA or prepared['protocol']['reference_sha256']!=file_hash(args.reference):
        raise ValueError('The writer check must use the original source data and cohort')
    expected = {}
    for entry in earlier['protocol']['episodes']:
        for i in (1,2):
            key = (entry['persona'],entry['witnesses'][i])
            expected.setdefault(key,[]).append(dict(target=entry['witnesses'][i-1],values=entry['values'][i-1:i+1]))
    positives = [r for r in prepared['candidates'] if (r['persona'],r['id']) in expected]
    others = [r for r in prepared['candidates'] if (r['persona'],r['id']) not in expected]
    chosen = positives + Random(SEED).sample(others,len(positives))
    chosen.sort(key=lambda r:(r['persona'],r['seq']))
    plan = dict(code_sha256=file_hash(Path(__file__)),data_sha256=DATA_SHA,reference_sha256=file_hash(args.reference),
                candidate_sha256=file_hash(args.candidates),model_revision=MODEL_REVISION,weights=list(SHARD_HASHES),
                prompt=PROMPT,batch_size=JUDGE_BATCH,output_tokens=JUDGE_OUTPUT,seed=SEED,
                scope='Exploratory writer check using the same candidate set. The prompt adds turn numbers '
                      'and asks for the most recent compatible predecessor. Evaluate all reviewed annotated '
                      'messages and a frozen sample of the other requests; no labels go into the prompt.')
    args.output.mkdir(parents=True,exist_ok=True)
    registered = args.output/'protocol.json'
    if registered.is_file() and read_json(registered)!=plan:
        raise ValueError('The exploratory writer check has a different registration')
    write_json(registered,plan)
    personas = {r['persona'] for r in chosen}
    positions = {}
    with args.data.open(encoding='utf-8') as source:
        for persona,line in enumerate(source):
            if persona in personas:
                positions[persona] = {r['id']:i for i,r in enumerate(user_notes(json.loads(line)),1)}
    prompts = []
    for row in chosen:
        original = json.loads(row['message'])
        turns = positions[row['persona']]
        if turns[row['id']]!=row['seq'] or any(turns[r['id']]>=row['seq'] for r in original['previous']):
            raise ValueError('A candidate was unseen at write time')
        past = sorted((dict(r,turn=turns[r['id']]) for r in original['previous']),key=lambda r:r['turn'])
        prompts.append(dict(previous=past,new_statement=original['new_statement'],new_turn=row['seq']))
    messages = [json.dumps(row,ensure_ascii=False) for row in prompts]
    reader = get_reader(args)
    replies = reader.generate_many(PROMPT,messages,JUDGE_OUTPUT,JUDGE_BATCH)
    rows = []
    for request,old,reply,message in zip(prompts,chosen,replies,messages,strict=True):
        prior = [dict(turn_id=c['id'],content=c['text']) for c in request['previous']]
        status,match = validate_match(reply,prior,request['new_statement'])
        key = (old['persona'],old['id'])
        gold = expected.get(key,[])
        strict = match is not None and any(
            match['target']==ref['target'] and all(answer_mentions(tokens(match[k]),v)
                                                  for k,v in zip(('old','new'),ref['values'],strict=True))
            for ref in gold)
        rows.append(dict(persona=old['persona'],id=old['id'],sources=old['sources'],
                         annotated=bool(gold),exact=strict,status=status,match=match,answer=reply,
                         original_input=input_size(reader.tokenizer,JUDGE,old['message']),
                         revised_input=input_size(reader.tokenizer,PROMPT,message)))
    summary = dict(rows=len(rows),annotated=len(positives),exact=sum(r['exact'] for r in rows),
                   annotated_status=dict(Counter(r['status'] for r in rows if r['annotated'])),
                   other_status=dict(Counter(r['status'] for r in rows if not r['annotated'])),
                   original_input=mean(r['original_input'] for r in rows),
                   revised_input=mean(r['revised_input'] for r in rows))
    write_json(args.output/'results.json',dict(protocol=plan,summary=summary,rows=rows))
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--candidates',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    experiment(parser.parse_args())
