"""Compare historical routing on untouched LongMemEval-S temporal questions."""
import argparse
import re
from pathlib import Path
from random import Random
from statistics import mean

from associative_memory.budget import tokenizer_fingerprint
from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import requested_view
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.natural_update_trial import (SOURCE_REV, SOURCE_SHA, TOKENIZER_SHA, VERIFY_PROMPT, checked_revision,
                                         context, get_encoder, get_sessions, pair_prompt, retrieve, word_metrics)


SEED = 20261207411
ARMS = ('semantic', 'recency', 'current_only', 'scope_aware', 'paired_timeline')
CUE = re.compile(r'\b(?:before|prior|previous\w*|original\w*|earlier|used to)\b', re.I)
CURRENT = re.compile(r'\b(?:current(?:ly)?|now|latest|most recent)\b', re.I)
PROMPT = ('Answer the question using the dated notes. If the question asks for the original or earlier '
          'state, answer from that time. If it asks for the current state, use the latest confirmed value. '
          'Use dates for intervals, order and comparisons. A [superseded] span is an old value. '
          'Reply with the shortest sufficient plain-text answer. If the notes do not answer, reply Unknown.')


def register(dataset, out, prior):
    if file_hash(dataset) != SOURCE_SHA:
        raise ValueError('The LongMemEval-S file differs from the pinned version')
    source = {r['question_id']:r for r in read_json(dataset)}
    already_used = set()
    for path in prior:
        earlier = read_json(path)
        if earlier['source_sha256'] != SOURCE_SHA:
            raise ValueError('An exclusion protocol refers to another dataset')
        already_used.update(k for group in earlier['selected'].values() for k in group)
    pools = {k:[] for k in ('historical_cue', 'other_temporal', 'ordinary_control')}
    for key, r in source.items():
        if key in already_used or key.endswith('_abs') or r['answer'] is None:
            continue
        if r['question_type'] not in ('temporal-reasoning','single-session-user'):
            continue
        if not set(r['answer_session_ids']) <= {s for _,s,_ in get_sessions(r)}:
            continue
        group = ('historical_cue' if CUE.search(r['question']) else 'other_temporal') if (
                 r['question_type']=='temporal-reasoning') else 'ordinary_control'
        pools[group].append(key)
    rng=Random(SEED)
    preferred=sorted(k for k in pools['ordinary_control'] if CURRENT.search(source[k]['question']))
    selected = dict(historical_cue=rng.sample(sorted(pools['historical_cue']),min(24,len(pools['historical_cue']))),
                    other_temporal=rng.sample(sorted(pools['other_temporal']),14))
    controls = rng.sample(preferred,min(10,len(preferred)))
    selected['ordinary_control'] = controls + rng.sample(sorted(set(pools['ordinary_control'])-set(controls)),10-len(controls))
    plan=dict(source_sha256=SOURCE_SHA,source_revision=SOURCE_REV,selected=selected,sample_seed=SEED,
              excluded_protocol_sha256=[file_hash(x) for x in prior],code_sha256=file_hash(Path(__file__)),
              router_sha256=file_hash(Path(__file__).parents[1]/'associative_memory/live_memory.py'),
              model_revision=MODEL_REVISION,weight_shas=list(SHARD_HASHES),precision='BF16', batch_size=8,
              tokenizer_sha256=TOKENIZER_SHA,evidence_tokens=2000,max_notes=10,arms=list(ARMS),reader_prompt=PROMPT,
              scope='Untouched temporal and ordinary-user questions from LongMemEval-S. The cue strata are '
                    'sampling groups, not labels for the answerer. Same note and token budgets for every arm. '
                    'Paired timeline adds two-way recall of verified versions only for explicit historical queries.')
    out.mkdir(parents=True,exist_ok=True)
    path=out/'protocol.json'
    if path.exists() and read_json(path)!=plan:
        raise ValueError('The registered independent comparison changed')
    if not path.exists():
        write_json(path,plan)
    print({k:len(v) for k,v in selected.items()},'explicit historical views',
          sum(requested_view(source[k]['question'])=='history' for v in selected.values() for k in v),flush=True)
    return plan,source


def evaluate(plan, source, out, model):
    prepared=read_json(out/'candidates.json')
    if prepared['protocol']!=plan:
        raise ValueError('Candidate registration differs')
    fingerprint=tokenizer_fingerprint()
    if fingerprint!=plan['tokenizer_sha256']:
        raise ValueError('Question budget tokenizer differs')
    checks=[(row,pair) for row in prepared['cases'] for pair in row['pairs']]
    prompts=[pair_prompt(row['notes'][str(pair['old'])],row['notes'][str(pair['new'])]) for row,pair in checks]
    votes=iter(model.generate_many(VERIFY_PROMPT,prompts,112,plan['batch_size']))
    ready=[]
    for row in prepared['cases']:
        notes=row['notes']
        recent={int(k):v for k,v in row['recent'].items()}
        ranked=sorted(recent,key=lambda i:(-recent[i],-i))
        masks,forward,backward={},{},{}
        decisions=[]
        for pair in row['pairs']:
            earlier,later=pair['old'],pair['new']
            response=next(votes)
            verified=checked_revision(response,notes[str(earlier)],notes[str(later)],allow_single_digit=True)
            if verified:
                masks[earlier]=[verified['old']]
                forward[earlier]=later
                backward.setdefault(later,earlier)
            decisions.append(dict(**pair,accepted=verified,response=response))
        q=source[row['id']]
        history=requested_view(q['question'])=='history'
        unmasked=context(ranked,notes,plan,fingerprint)
        current=context(ranked,notes,plan,fingerprint,masks,forward)
        versions=context(ranked,notes,plan,fingerprint,links={**forward,**backward}) if history and forward else None
        contexts=dict(semantic=context(row['semantic'],notes,plan,fingerprint),recency=unmasked,current_only=current,
                      scope_aware=unmasked if history else current,paired_timeline=versions or (unmasked if history else current))
        ready.append(dict(id=row['id'],category=row['category'],history=history,contexts=contexts,decisions=decisions))
    write_json(out/'contexts.json',dict(protocol=plan,cases=ready))
    prompts=[]
    for row in ready:
        q=source[row['id']]
        prompts.extend(v['text']+f"\nQuestion as of {q['question_date']}: {q['question']}" for v in row['contexts'].values())
    generated=iter(model.generate_many(PROMPT,prompts,72,plan['batch_size']))
    cases=[]
    for row in ready:
        q=source[row['id']]
        gold=set(q['answer_session_ids'])
        arms={}
        for arm,v in row['contexts'].items():
            answer=next(generated)
            f1,exact=word_metrics(answer,str(q['answer']))
            arms[arm]=dict(answer=answer,f1=f1,exact=exact,marked_recall=len(gold&set(v['sessions']))/len(gold),
                           all_marked_visible=gold<=set(v['sessions']))
        cases.append(dict(id=row['id'],category=row['category'],history=row['history'],question=q['question'],
                          reference=q['answer'],accepted=sum(bool(x['accepted']) for x in row['decisions']),arms=arms))
    return cases


def summarize(cases):
    groups=dict(all=cases,recognized_history=[r for r in cases if r['history']])
    for row in cases:
        groups.setdefault(row['category'],[]).append(row)
    return {group:{arm:dict(n=len(rows),f1=100*mean(r['arms'][arm]['f1'] for r in rows),
                    exact=sum(r['arms'][arm]['exact'] for r in rows),
                    evidence_recall=100*mean(r['arms'][arm]['marked_recall'] for r in rows),
                    all_marked=sum(r['arms'][arm]['all_marked_visible'] for r in rows)) for arm in ARMS}
            for group,rows in groups.items() if rows}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('register','retrieve','answer'))
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--exclude',type=Path,nargs='+',required=True)
    p.add_argument('--encoder',type=Path)
    p.add_argument('--model-dir',type=Path)
    args=p.parse_args()
    plan,source=register(args.data,args.output,args.exclude)
    if args.action=='retrieve':
        retrieve(plan,source,args.output,get_encoder(args.encoder))
    elif args.action=='answer':
        model=DcuModel(args.model_dir,args.output/'receipts')
        cases=evaluate(plan,source,args.output,model)
        summary=summarize(cases)
        write_json(args.output/'answers.json',dict(protocol=plan,summary=summary,cases=cases,
                   requests=model.fresh,batches=model.fresh_batches))
        print(summary,flush=True)
