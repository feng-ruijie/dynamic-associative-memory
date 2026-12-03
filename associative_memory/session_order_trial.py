"""Change evidence order while preserving exact passages and reader settings."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from .budget import count_tokens, tokenizer_fingerprint
from .cli import read_json, write_json
from .evidence import source_context
from .excerpt_budget_trial import prepare
from .local_smoke import object_schema, text
from .model_cache import ModelCache, ROOT
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer, verify_response
from .reader import SHORT_READER, is_refusal
from .store import Store
from .usage_data import digest


def priority_context(ids, passages, sessions, ranks):
    groups = defaultdict(list)
    for sid in ids:
        groups[sessions[sid]].append(sid)
    ordered = sorted(groups.values(),key=lambda group:min(ranks[s] for s in group))
    return '\n'.join(passages[sid] for group in ordered for sid in group)


def experiment(run, baseline_run, out):
    baseline = read_json(baseline_run/'scores.json')
    inherited = baseline['protocol']
    official = read_json(run/'protocol.json')
    if digest(run/'protocol.json')!=inherited['benchmark_sha256'] or digest(SOURCE)!=official['source_sha256']:
        raise ValueError('The short-context baseline has different provenance')
    namespace = inherited['namespace']
    plan = dict(code_sha256=digest(Path(__file__)),baseline_sha256=digest(baseline_run/'scores.json'),
                original_budget=inherited['baseline_budget'],budget=inherited['lower_budget'],
                benchmark_sha256=digest(run/'protocol.json'),namespace=namespace,questions=inherited['questions'],
                primary='Mean paired author word-set F1 with identical evidence turns.',
                ordering='Sort sessions by their best-ranked included note. Keep turns in chronological order within a session. '
                         'Use original chronology when the permutation would exceed the token budget.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The session-order protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    pending = prepare(run,plan,baseline['cases'])
    with Store(run/'memory.sqlite') as store:
        raw = {r['interaction_id']:r for r in store.list_raw(namespace)}
        notes = {n['memory_id']:n['source_ids'] for n in store.list_nodes(namespace)}
    sessions = {sid:r['session_id'] for sid,r in raw.items()}
    passages = {sid:source_context([dict(source_ids=[sid])],raw)[0] for sid in raw}
    tokenizer = tokenizer_fingerprint()
    cache = ModelCache(max_calls=len(pending),context_length=inherited['window'])
    if cache.digests!=read_json(run/'inference.json')['digests']:
        raise ValueError('Local model version changed')
    rows = []
    for old,retrieved,_ in pending:
        base = old['lower']
        question = old['question']
        ids = retrieved['source_ids']
        if '\n'.join(passages[sid] for sid in ids)!=retrieved['context']:
            raise ValueError('The preserved passages do not reproduce the original context')
        verification = dict(answer=base['answer'],answer_key=base['receipt'],context=retrieved['context'],
                            actual_citations=base['citation'])
        verify_response(verification,cache.digests[cache.client.model],inherited['temperature'],deployment_question=question)
        ranks = {}
        for rank,row in enumerate(retrieved['ranked']):
            for sid in notes[row['memory_id']]:
                ranks.setdefault(sid,rank)
        context = priority_context(ids,passages,sessions,ranks)
        fallback = count_tokens(context,tokenizer)>plan['budget']
        if fallback:
            context = retrieved['context']
        schema = object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ids}}})
        messages = [dict(role='system',content=SHORT_READER),
                    dict(role='user',content=context+'\nQuestion: '+question)]
        response = cache.chat(messages,schema,'session_order_reader',inherited['output_limit'],
                              temperature=inherited['temperature'])
        value = json.loads(response['message']['content'])
        if not set(value['source_ids'])<=set(ids):
            raise ValueError('Reader cited a source absent from the context')
        rows.append(dict(index=old['index'],question=question,sources=ids,fallback=fallback,
                         permuted=context!=retrieved['context'],chronology=base,
                         session_priority=dict(answer=value['answer'],citation=value['source_ids'],
                                               input_tokens=response['prompt_eval_count'],
                                               evidence_tokens=count_tokens(context,tokenizer),receipt=cache.log[-1]['key'])))
    qa = read_json(SOURCE)[official['sample_index']]['qa']
    qa_class,score = author_scorer()
    for row in rows:
        question = qa[row['index']]
        if question['question']!=row['question']:
            raise ValueError('Question differs from the verified baseline')
        label = qa_class(question=question['question'],answer=question['answer'],
                         category=question['category'],evidence=question['evidence'])
        tested = row['session_priority']
        tested.update(f1=score(tested['answer'],label,False)[1]['f1'],refusal=is_refusal(tested['answer']))
        row['reference'] = label.reference()
    summary = {arm:dict(f1=100*mean(r[arm]['f1'] for r in rows),refusals=sum(r[arm]['refusal'] for r in rows))
               for arm in ('chronology','session_priority')}
    write_json(out/'scores.json',dict(protocol=plan,summary=summary,n_permuted=sum(r['permuted'] for r in rows),
                                     fallbacks=sum(r['fallback'] for r in rows),cases=rows,calls=cache.log,cloud_calls=0))
    print(namespace,summary,'permutations',sum(r['permuted'] for r in rows),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_pilot_40')
    parser.add_argument('--baseline',type=Path,default=ROOT/'runs/answer_budget_conv26')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.run,args.baseline,args.output)
