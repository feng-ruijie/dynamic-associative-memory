"""Repeat the token-budget comparison on the benchmark's forced-choice cases."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

from .answer_budget_trial import LOWER_BUDGET
from .cli import read_json, write_json
from .config import Config
from .model_cache import ModelCache, ROOT, SemanticEncoder
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer, verify_response
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


SCHEMA = {'type':'object','properties':{'answer':{'type':'string'}},'required':['answer'],'additionalProperties':False}


def contexts(run, public, selected):
    snapshot = run/'memory.sqlite'
    checksum = digest(snapshot)
    ns = public['namespace']
    pairs = []
    with Store(snapshot) as source, Store(':memory:') as trial:
        source.conn.backup(trial.conn)
        rid = ns+'__compact_paired'
        original = Config(**trial.get_run(rid)['config'])
        if original.budget_tokens!=public['our_memory_budget']:
            raise ValueError('Original retrieval budget changed')
        lower = replace(original,budget_tokens=LOWER_BUDGET)
        sid = ns+'__shorter_choice_evidence'
        trial.create_run(sid,ns,'static',lower.to_dict())
        cache = OfflineEmbeddingCache(original.embedding_digest)
        encoder = SemanticEncoder(cache)
        base_retriever,small_retriever = Retriever(trial,encoder,original),Retriever(trial,encoder,lower)
        for index in selected:
            stored = read_json(run/f'q{index:04}.json')
            q = stored['question']
            base = base_retriever.retrieve(rid,q)
            short = small_retriever.retrieve(sid,q)
            if (base['context']!=stored['ours']['context'] or base['candidate_ids']!=short['candidate_ids']
                    or short['context_tokens']>LOWER_BUDGET):
                raise ValueError('Frozen paired context did not reproduce')
            author = stored['author']
            if author['prompt'].count(author['context'])!=1:
                raise ValueError('Cannot identify the original prompt evidence block')
            pairs.append((index,stored,short,author['prompt'].replace(author['context'],base['context'],1),
                          author['prompt'].replace(author['context'],short['context'],1)))
    if digest(snapshot)!=checksum or any(not r['cached'] for r in cache.log):
        raise ValueError('Frozen retrieval changed the snapshot or made an embedding request')
    return pairs


def experiment(run, out):
    public = read_json(run/'protocol.json')
    old = read_json(run/'scores.json')
    if (old['protocol']!=public or old['verified_answers']!=3*len(public['questions'])
            or digest(SOURCE)!=public['source_sha256']):
        raise ValueError('The recorded public comparison is unverified or changed')
    selected = [i for i in public['questions'] if read_json(run/f'q{i:04}.json')['category']==5]
    spec = dict(code_sha256=digest(Path(__file__)),benchmark_sha256=digest(run/'protocol.json'),
                namespace=public['namespace'],questions=selected,budgets=[public['our_memory_budget'],LOWER_BUDGET],
                instruction='Use the same authors\' forced-choice prompt and the same option order. Only replace the evidence block.',
                temperature=public['choice_temperature'],
                primary='Correct adversarial refusals under the authors\' corrected reference policy.')
    out.mkdir(parents=True,exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed)!=spec:
        raise ValueError('The forced-choice budget protocol changed')
    if not fixed.exists():
        write_json(fixed,spec)
    prepared = contexts(run,public,selected)
    cache = ModelCache(max_calls=len(prepared),context_length=public['server_context'])
    if cache.digests!=read_json(run/'inference.json')['digests']:
        raise ValueError('Local model version changed')
    rows = []
    for i,stored,short,old_prompt,new_prompt in prepared:
        baseline = stored['ours']
        verify_response(baseline,cache.digests[cache.client.model],spec['temperature'],stored_prompt=old_prompt)
        messages = [dict(role='system',content='You must respond with a JSON object.'),
                    dict(role='user',content=new_prompt)]
        reply = cache.chat(messages,SCHEMA,'choice_budget_reader',2048,temperature=spec['temperature'])
        answer = json.loads(reply['message']['content'])['answer']
        rows.append(dict(index=i,question=stored['question'],
            original=dict(answer=baseline['answer'],evidence_tokens=baseline['context_tokens'],receipt=baseline['answer_key']),
            lower=dict(answer=answer,evidence_tokens=short['context_tokens'],receipt=cache.log[-1]['key'])))
    sample = read_json(SOURCE)[public['sample_index']]
    qa_class, score = author_scorer()
    for row in rows:
        q = sample['qa'][row['index']]
        if q['question']!=row['question'] or q['category']!=5:
            raise ValueError('Forced-choice label differs from the frozen question')
        label = qa_class(question=q['question'],answer=q.get('answer'),evidence=q['evidence'],category=5,
                         adversarial_answer=q['adversarial_answer'])
        row['reference'] = label.reference()
        for arm in ('original','lower'):
            metrics = score(row[arm]['answer'],label,False)[1]
            row[arm].update(correct=metrics['adversarial_correct'],f1=metrics['f1'])
    summary = {arm:dict(correct=sum(r[arm]['correct'] for r in rows),n=len(rows),
                       f1=100*mean(r[arm]['f1'] for r in rows),
                       mean_context_tokens=mean(r[arm]['evidence_tokens'] for r in rows))
               for arm in ('original','lower')}
    write_json(out/'scores.json',dict(protocol=spec,summary=summary,cases=rows,calls=cache.log,cloud_calls=0))
    print(public['namespace'],summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_pilot_40')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.run,args.output)
