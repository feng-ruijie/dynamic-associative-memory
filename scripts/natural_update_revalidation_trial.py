"""Replay frozen verification outputs with boundary-checked single-digit values."""
import argparse
from pathlib import Path
from statistics import mean

from associative_memory.budget import tokenizer_fingerprint
from associative_memory.cli import read_json, write_json
from scripts.live_memory_trial import DcuModel, file_hash
from scripts.natural_update_trial import ANSWER_PROMPT, SOURCE_SHA, checked_revision, context, word_metrics


def compare(old_run, out, source_file, model_dir):
    if file_hash(source_file) != SOURCE_SHA:
        raise ValueError('Expected the pinned LongMemEval-S release')
    plan = read_json(old_run/'protocol.json')
    candidates = read_json(old_run/'candidates.json')
    previous = read_json(old_run/'contexts.json')
    answers = read_json(old_run/'answers.json')
    if any(s['protocol'] != plan for s in (candidates,previous,answers)):
        raise ValueError('The verification inputs describe different cohorts')
    new_plan = dict(protocol_sha256=file_hash(old_run/'protocol.json'),
                    old_contexts_sha256=file_hash(old_run/'contexts.json'),
                    old_answers_sha256=file_hash(old_run/'answers.json'),
                    code_sha256=file_hash(Path(__file__)),
                    change='Allow a single digit only when it is a unique whole-token quotation.')
    out.mkdir(parents=True, exist_ok=True)
    path = out/'protocol.json'
    if path.exists() and read_json(path) != new_plan:
        raise ValueError('The saved replay protocol differs')
    if not path.exists():
        write_json(path,new_plan)
    fingerprint = tokenizer_fingerprint()
    if fingerprint != plan['tokenizer_sha256']:
        raise ValueError('The budget tokenizer differs from the original comparison')
    original = {r['id']:r for r in candidates['cases']}
    qa = {r['question_id']:r for r in read_json(source_file)}
    pending = []
    for row in previous['cases']:
        identifier = row['id']
        candidate = original[identifier]
        notes = candidate['notes']
        masks, links, added = {}, {}, []
        for vote in row['decisions']:
            old,new = vote['old'],vote['new']
            revised = checked_revision(vote['response'],notes[str(old)],notes[str(new)],allow_single_digit=True)
            if vote['accepted'] and revised != vote['accepted']:
                raise ValueError('The small validation relaxation rejected a previously accepted update')
            if revised is not None:
                masks[old] = [revised['old']]
                links[old] = new
                if not vote['accepted']:
                    added.append(dict(old=old,new=new,quoted=revised))
        if added:
            recent = {int(k):v for k,v in candidate['recent'].items()}
            order = sorted(recent,key=lambda i:(-recent[i],-i))
            updated = context(order,notes,plan,fingerprint,masks,links)
            pending.append(dict(id=identifier,category=row['category'],added=added,notes=updated,
                                changed=updated['text'] != row['contexts']['verified_update']['text']))
    changed = [r for r in pending if r['changed']]
    print(len(pending),'cases with new valid quotes;',len(changed),'changed prompts',flush=True)
    if changed:
        prompts = [r['notes']['text']+f"\nQuestion as of {qa[r['id']]['question_date']}: {qa[r['id']]['question']}"
                   for r in changed]
        model = DcuModel(model_dir,out/'receipts')
        new = dict(zip((r['id'] for r in changed),model.generate_many(ANSWER_PROMPT,prompts,72,plan['batch_size'])))
    else:
        new = {}
    pairs = []
    for row in answers['cases']:
        key = row['id']
        if key in new:
            old = row['arms']['verified_update']
            f1,exact = word_metrics(new[key],str(qa[key]['answer']))
            pairs.append(dict(id=key,category=row['category'],reference=qa[key]['answer'],before=old['answer'],after=new[key],
                              f1_before=old['f1'],f1_after=f1,exact_before=old['exact'],exact_after=exact))
    write_json(out/'replay.json',dict(protocol=new_plan,candidates=pending,changed_answers=pairs))
    print(pairs,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--model-dir',type=Path,required=True)
    args=p.parse_args()
    compare(args.original,args.output,args.data,args.model_dir)
