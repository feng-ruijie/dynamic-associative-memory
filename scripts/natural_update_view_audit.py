"""Replay explicit historical questions using their recorded unmasked response."""
import argparse
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import requested_view
from scripts.live_memory_trial import file_hash
from scripts.natural_update_trial import SOURCE_SHA


def audit(directory, dataset, out):
    if file_hash(dataset) != SOURCE_SHA:
        raise ValueError('Unexpected LongMemEval-S dataset')
    answers = read_json(directory/'answers.json')
    questions = {r['question_id']:r for r in read_json(dataset)}
    rows = []
    for row in answers['cases']:
        q = questions[row['id']]
        history = requested_view(q['question']) == 'history'
        literal = row['arms']['verified_update']
        unmasked = row['arms']['recency']
        selected = unmasked if history else literal
        rows.append(dict(id=row['id'],category=row['category'],asks_history=history,
                         question=q['question'],reference=q['answer'],arms={'recency':unmasked,
                         'current_only':literal,'scope_aware':selected}))
    details = {}
    for label, group in [('all', rows), ('knowledge-update', [r for r in rows if r['category']=='knowledge-update']),
                         ('explicit_history', [r for r in rows if r['asks_history']])]:
        if group:
            details[label] = dict(n=len(group), history=sum(x['asks_history'] for x in group),
                                  f1={a:100*mean(r['arms'][a]['f1'] for r in group) for a in group[0]['arms']},
                                  exact={a:sum(r['arms'][a]['exact'] for r in group) for a in group[0]['arms']})
    out.parent.mkdir(parents=True,exist_ok=True)
    write_json(out,dict(summary=details,cases=rows,source_sha256=file_hash(directory/'answers.json'),
                       scope='Post-run audit that reuses the original unmasked response when the question explicitly asks for a prior value. No additional inference.'))
    print(details,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    audit(args.run,args.data,args.output)
