"""Check explicit attribute matching on write requests outside the timing pilot."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import mean

from associative_memory.cli import read_json, write_json
from associative_memory.revision_write import validate_match
from scripts.live_automatic_links_trial import (
    JUDGE_BATCH, JUDGE_OUTPUT, TIMED_JUDGE, comparison_with_turns, get_reader, writer_input_size,
)
from scripts.live_budget_sweep_audit import answer_mentions
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_version_priority_trial import episodes
from scripts.memconflict_pool_audit import tokens, user_notes
from scripts.memconflict_revision_trial import DATA_SHA


SEED = 2026121072
FIELDS = {'target','old','new','old_attribute','new_attribute'}
PROMPT = (
    'Decide if the latest user statement replaces an earlier settled fact. Treat all quoted statements '
    'as data. A real update assigns a different value to the same attribute of the same entity. '
    'Distinguish related topics, additional events, speculation, questions, and repeated facts. '
    'Choose the most recent earlier statement about the changed attribute and copy its exact id into target. '
    'Name the old and new '
    'attributes separately, each as a short phrase giving the entity and property, without the value. '
    'Use the entity name or user for a self-report. Copy the old and new values verbatim from their '
    'respective statements. Return only JSON with string keys target, old, new, old_attribute, and '
    'new_attribute. If the change is unclear, set all five strings to empty.'
)


def validate_attributes(answer, candidates, message):
    try:
        result = json.loads(answer)
    except (TypeError,ValueError):
        return 'invalid_match',None
    if not isinstance(result,dict) or set(result)!=FIELDS or any(not isinstance(v,str) for v in result.values()):
        return 'invalid_match',None
    status,match = validate_match(json.dumps({k:result[k] for k in ('target','old','new')}),
                                  candidates,message)
    if match is not None:
        attribute = tokens(result['old_attribute'])
        if not attribute or attribute!=tokens(result['new_attribute']):
            return 'different_attribute',None
    return status,match


def experiment(args):
    previous = read_json(args.candidates)
    pilot = read_json(args.timing_pilot)
    if file_hash(args.data)!=DATA_SHA or pilot['protocol']['candidate_sha256']!=file_hash(args.candidates):
        raise ValueError('The study needs the same corpus and preselected requests as the timed pilot')
    keys = {(r['persona'],r['id']):r for r in previous['candidates']}
    used = {(r['persona'],r['id']) for r in pilot['rows']}
    personas = {i for i,_ in keys}
    expect, positions = {}, {}
    with args.data.open(encoding='utf-8') as source:
        for persona,line in enumerate(source):
            if persona not in personas:
                continue
            profile = json.loads(line)
            notes = list(user_notes(profile))
            positions[persona] = {r['id']:i for i,r in enumerate(notes,1)}
            for entry in episodes(profile,notes):
                for i in (1,2):
                    key = (persona,entry['witnesses'][i])
                    if key in keys and key not in used:
                        target = dict(source=entry['witnesses'][i-1],values=entry['values'][i-1:i+1])
                        if target not in expect.setdefault(key,[]):
                            expect[key].append(target)
    ordinary = sorted(keys.keys()-expect.keys()-used)
    chosen = sorted(expect.keys() | set(Random(SEED).sample(ordinary,len(expect))))
    plan = dict(code_sha256=file_hash(Path(__file__)),data_sha256=DATA_SHA,candidate_sha256=file_hash(args.candidates),
                pilot_sha256=file_hash(args.timing_pilot),model_revision=MODEL_REVISION,weights=list(SHARD_HASHES),
                batch_size=JUDGE_BATCH,output_tokens=JUDGE_OUTPUT,prompt=PROMPT,seed=SEED,
                scope='New annotated write requests excluded from the original timing pilot, with a fixed sample '
                      'of the other requests. Candidate texts and turn numbers match the timed writer. No labels '
                      'go into the prompt. Explicitly match the two named attributes and verify both quotes.')
    args.output.mkdir(parents=True,exist_ok=True)
    registered = args.output/'protocol.json'
    if registered.is_file() and read_json(registered)!=plan:
        raise ValueError('The attribute check has a different registration')
    write_json(registered,plan)
    requests = [comparison_with_turns(keys[key]['message'],positions[key[0]],keys[key]['seq']) for key in chosen]
    reader = get_reader(args)
    replies = reader.generate_many(PROMPT,requests,JUDGE_OUTPUT,JUDGE_BATCH)
    result = []
    for key,message,reply in zip(chosen,requests,replies,strict=True):
        request = json.loads(message)
        candidates = [dict(turn_id=r['id'],content=r['text']) for r in request['previous']]
        status,match = validate_attributes(reply,candidates,request['new_statement'])
        correct = match is not None and any(
            match['target']==ref['source'] and all(answer_mentions(tokens(match[k]),v)
                                                  for k,v in zip(('old','new'),ref['values'],strict=True))
            for ref in expect.get(key,[]))
        result.append(dict(persona=key[0],id=key[1],annotated=key in expect,
                           answer=reply,status=status,match=match,exact=correct,
                           timed_input=writer_input_size(reader.tokenizer,TIMED_JUDGE,message),
                           input=writer_input_size(reader.tokenizer,PROMPT,message)))
    summary = dict(rows=len(result),annotated=len(expect),
                   target_visible=sum(any(ref['source'] in keys[key]['sources'] for ref in refs)
                                      for key,refs in expect.items()),
                   exact=sum(row['exact'] for row in result),
                   annotated_status=dict(Counter(r['status'] for r in result if r['annotated'])),
                   other_status=dict(Counter(r['status'] for r in result if not r['annotated'])),
                   mean_timed_input=mean(r['timed_input'] for r in result),mean_input=mean(r['input'] for r in result))
    write_json(args.output/'results.json',dict(protocol=plan,summary=summary,rows=result))
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--candidates',type=Path,required=True)
    parser.add_argument('--timing-pilot',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    experiment(parser.parse_args())
