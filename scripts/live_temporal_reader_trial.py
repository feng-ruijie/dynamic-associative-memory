"""Test a narrower temporal instruction on the same saved evidence and input caps."""
import argparse
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json, write_json
from scripts.live_automatic_links_trial import get_reader
from scripts.live_budget_sweep_audit import answer_flags
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_version_holdout_trial import ANSWER_TOKENS, BATCH, CAPS, VIEWS


PROMPT = (
    'Use user statements at or before the boundary. Track the same entity and attribute. Higher turn '
    'numbers are later. Current: choose its latest stated value. Just before the last change: find its '
    'latest value, then the closest earlier different value. Repetitions and hypotheticals are not '
    'changes. Give only the requested value, or Unknown if the evidence does not support it.'
)


def input_size(tokenizer, prompt, message):
    chat = [dict(role='system',content=prompt),dict(role='user',content=message)]
    return len(tokenizer.apply_chat_template(chat,tokenize=True,add_generation_prompt=True,
                                             enable_thinking=False,return_dict=True)['input_ids'])


def experiment(args):
    saved = read_json(args.reference)
    reference = saved['protocol']
    if (reference['model_revision']!=MODEL_REVISION or reference['model_weights']!=list(SHARD_HASHES)
            or reference['batch_size']!=BATCH or reference['answer_tokens']!=ANSWER_TOKENS
            or reference['caps']!=list(CAPS)):
        raise ValueError('The reference uses a different model, generation setting, or token cap')
    questions = {(index,kind,cap,view) for index,entry in enumerate(reference['episodes'])
                 for kind in {row['kind'] for row in entry['questions']} for cap in CAPS for view in VIEWS}
    frozen = saved['rows']
    if len(frozen)!=len(questions) or {(r['episode'],r['kind'],r['cap'],r['view']) for r in frozen}!=questions:
        raise ValueError('The source must contain every frozen comparison exactly once')
    plan = dict(code_sha256=file_hash(Path(__file__)),reference_sha256=file_hash(args.reference),
                model_revision=MODEL_REVISION,weights=list(SHARD_HASHES),batch_size=BATCH,
                answer_tokens=ANSWER_TOKENS,prompt=PROMPT,old_prompt=reference['prompt'],caps=list(CAPS),
                scope='Exploratory prompt-only comparison on the same previously evaluated messages. '
                      'The question, source excerpts, ordering, and model stay fixed.')
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output/'protocol.json'
    if not path.is_file():
        write_json(path,plan)
    elif read_json(path)!=plan:
        raise ValueError('The reader trial has a different frozen protocol')
    reader = get_reader(args)
    rows = []
    for old in frozen:
        message = old['message']
        previous = input_size(reader.tokenizer,reference['prompt'],message)
        count = input_size(reader.tokenizer,PROMPT,message)
        if previous!=old['input_tokens'] or count>old['cap']:
            raise ValueError('A prompt was not compared under its registered token cap')
        rows.append(dict(old,input_tokens=count,old_input_tokens=previous,
                         old_correct=old['correct'],old_answer=old['answer']))
    replies = reader.generate_many(PROMPT,[r['message'] for r in rows],ANSWER_TOKENS,BATCH)
    for item,reply in zip(rows,replies,strict=True):
        del item['message']
        item.update(answer=reply,**answer_flags(reply,item['expected'],item['alternatives']))
    summary = []
    for view in VIEWS:
        for cap in CAPS:
            for kind in ('all','current','previous'):
                group = [r for r in rows if r['cap']==cap and r['view']==view
                         and (kind=='all' or kind==r['kind'])]
                summary.append(dict(view=view,cap=cap,kind=kind,n=len(group),
                                    old_correct=sum(r['old_correct'] for r in group),
                                    correct=sum(r['correct'] for r in group),
                                    wins=sum(r['correct'] and not r['old_correct'] for r in group),
                                    losses=sum(r['old_correct'] and not r['correct'] for r in group),
                                    mean_old_input=mean(r['old_input_tokens'] for r in group),
                                    mean_input=mean(r['input_tokens'] for r in group)))
    write_json(args.output/'results.json',dict(protocol=plan,rows=rows,summary=summary))
    print(summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    experiment(parser.parse_args())
