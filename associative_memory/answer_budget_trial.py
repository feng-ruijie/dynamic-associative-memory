"""Measure the answer quality and prompt cost of reducing the evidence budget."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

from .cli import read_json, write_json
from .config import Config
from .local_smoke import object_schema, text
from .model_cache import ModelCache, ROOT, SemanticEncoder
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer, compact_ids, verify_response
from .reader import SHORT_READER, is_refusal
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


LOWER_BUDGET = 1024


def generate_pairs(run, namespace, questions, settings):
    snapshot = run/'memory.sqlite'
    checksum = digest(snapshot)
    pending = []
    with Store(snapshot) as source, Store(':memory:') as trial:
        source.conn.backup(trial.conn)
        standard = namespace+'__compact_paired'
        original = Config(**trial.get_run(standard)['config'])
        if original.budget_tokens!=settings['baseline_budget'] or original.evidence_layout!='compact':
            raise ValueError('Expected the original compact inference profile')
        vector_cache = OfflineEmbeddingCache(original.embedding_digest)
        encoder = SemanticEncoder(vector_cache)
        smaller = replace(original,budget_tokens=LOWER_BUDGET)
        smaller_id = namespace+'__shorter_evidence'
        trial.create_run(smaller_id,namespace,'static',smaller.to_dict())
        main = Retriever(trial,encoder,original)
        short = Retriever(trial,encoder,smaller)
        for index in questions:
            saved = read_json(run/f'q{index:04}.json')
            question = saved['question']
            baseline = main.retrieve(standard,question)
            if baseline['context']!=saved['ours']['context']:
                raise ValueError('The recorded context did not reproduce')
            smaller_result = short.retrieve(smaller_id,question)
            if smaller_result['context_tokens']>LOWER_BUDGET or smaller_result['candidate_ids']!=baseline['candidate_ids']:
                raise ValueError('Budget change altered the candidate pool or exceeded the cap')
            pending.append((index,saved,smaller_result))
    if digest(snapshot)!=checksum or any(not r['cached'] for r in vector_cache.log):
        raise ValueError('Frozen replay changed a snapshot or made an embedding request')

    cache = ModelCache(max_calls=len(questions),context_length=settings['window'])
    if cache.digests!=read_json(run/'inference.json')['digests']:
        raise ValueError('The current local models differ from the original comparison')
    answers = []
    for index,saved,shorter in pending:
        q = saved['question']
        old = saved['ours']
        prompt_count,output_count = verify_response(old,cache.digests[cache.client.model],settings['temperature'],
                                                   deployment_question=q)
        ids = shorter['source_ids']
        schema = object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ids}}})
        messages = [dict(role='system',content=SHORT_READER),
                    dict(role='user',content=shorter['context']+'\nQuestion: '+q)]
        result = cache.chat(messages,schema,'lower_budget_reader',settings['output_limit'],temperature=settings['temperature'])
        value = json.loads(result['message']['content'])
        if not set(value['source_ids'])<=set(ids):
            raise ValueError('Answer cited a source absent from its context')
        answers.append(dict(index=index,question=q,
            original=dict(answer=old['answer'],evidence_tokens=old['context_tokens'],prompt_tokens=prompt_count,
                          answer_tokens=output_count,sources=compact_ids(old['context']),citation=old['actual_citations'],
                          receipt=old['answer_key']),
            lower=dict(answer=value['answer'],evidence_tokens=shorter['context_tokens'],
                       prompt_tokens=result['prompt_eval_count'],answer_tokens=result['eval_count'],
                       sources=ids,citation=value['source_ids'],receipt=cache.log[-1]['key'])))
    return answers,cache.log


def run_trial(run, out):
    public = read_json(run/'protocol.json')
    scored = read_json(run/'scores.json')
    if scored['protocol']!=public or scored['verified_answers']!=3*len(public['questions']):
        raise ValueError('The public baseline has not been verified')
    if digest(SOURCE)!=public['source_sha256']:
        raise ValueError('The public dataset differs from the verified result')
    selected = [i for i in public['questions'] if read_json(run/f'q{i:04}.json')['category']!=5]
    settings = dict(baseline_budget=public['our_memory_budget'],lower_budget=LOWER_BUDGET,
                    window=public['server_context'],temperature=public['answer_temperature'],output_limit=2048)
    plan = dict(code_sha256=digest(Path(__file__)),benchmark_sha256=digest(run/'protocol.json'),
                memory_sha256=digest(run/'memory.sqlite'),namespace=public['namespace'],questions=selected,**settings,
                primary='Author word-set F1 on all paired answerable questions.',
                secondary='Refusals, evidence recall for valid annotations, and actual input and output token counts.')
    out.mkdir(parents=True,exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed)!=plan:
        raise ValueError('The budget trial protocol changed')
    if not fixed.exists():
        write_json(fixed,plan)
    rows,calls = generate_pairs(run,public['namespace'],selected,settings)
    sample = read_json(SOURCE)[public['sample_index']]
    valid_annotations = {r['qid']:r['ours']['evidence_recall'] is not None for r in scored['cases']}
    qa_class,score = author_scorer()
    for row in rows:
        label = sample['qa'][row['index']]
        q = qa_class(question=label['question'],answer=label['answer'],category=label['category'],
                     evidence=label['evidence'],adversarial_answer=label.get('adversarial_answer'))
        if row['question']!=q.question:
            raise ValueError('Question differs from the frozen evaluation dataset')
        gold = set(q.evidence or [])
        row['reference'] = q.reference()
        for arm in ('original','lower'):
            result = row[arm]
            result.update(f1=score(result['answer'],q,False)[1]['f1'],refusal=is_refusal(result['answer']),
                          recall=len(gold.intersection(result['sources']))/len(gold)
                          if valid_annotations[f"q{row['index']:04}"] else None)
    summary = {}
    for arm in ('original','lower'):
        cases = [r[arm] for r in rows]
        summary[arm] = dict(f1=100*mean(r['f1'] for r in cases),refusals=sum(r['refusal'] for r in cases),
                            evidence_recall=100*mean(r['recall'] for r in cases if r['recall'] is not None),
                            mean_full_input_tokens=mean(r['prompt_tokens'] for r in cases),
                            mean_evidence_tokens=mean(r['evidence_tokens'] for r in cases),
                            mean_generated_tokens=mean(r['answer_tokens'] for r in cases))
    write_json(out/'scores.json',dict(protocol=plan,summary=summary,cases=rows,calls=calls,cloud_calls=0))
    print(public['namespace'],summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_pilot_40')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run_trial(args.run,args.output)
