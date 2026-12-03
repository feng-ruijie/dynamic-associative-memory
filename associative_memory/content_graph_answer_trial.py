"""Pair answers at a 2000-token context limit with and without content edges."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .budget import count_tokens
from .cli import read_json, write_json
from .config import Config
from .evidence import source_context
from .evidence_budget_trial import NAMESPACES, questions
from .local_smoke import object_schema, text
from .model_cache import ModelCache, ROOT, SemanticEncoder
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer
from .reader import SHORT_READER, is_refusal, read_evidence
from .retrieval import Retriever
from .store import Store
from .usage_data import digest


BUDGET = 2000


def register_replication(run, out):
    """Freeze the same graph ablation before reading the replication's answers."""
    comparison = read_json(run/'protocol.json')
    sample = read_json(SOURCE)[comparison['sample_index']]
    question_ids = [i for i in comparison['questions'] if sample['qa'][i]['category']!=5]
    spec = dict(comparison=digest(run/'protocol.json'), method_sha256=digest(Path(__file__)),
                namespace=sample['sample_id'],questions=question_ids, arms=['static','vector'],
                primary='Mean author word-set F1 on all sampled answerable questions.',
                secondary='Refusals, marked evidence recall and input token counts.',
                comparison_rule='Same compact profile, Qwen models, reader, generation temperature and budget; content edges removed only in vector arm.')
    out.mkdir(parents=True,exist_ok=True)
    path = out/'protocol.json'
    if path.exists() and read_json(path)!=spec:
        raise ValueError('Preregistered graph ablation changed')
    if not path.exists():
        write_json(path,spec)
    return spec


def score_replication(run, out):
    protocol = register_replication(run,out)
    comparison = read_json(run/'protocol.json')
    scored = read_json(run/'scores.json')
    if scored['protocol']!=comparison or scored['verified_answers']!=3*len(comparison['questions']):
        raise ValueError('The main comparison must pass its evidence audit first')
    ns = protocol['namespace']
    spec = comparison['our_configuration']
    config = Config(**spec)
    cache = ModelCache(max_calls=80,context_length=comparison['server_context'])
    if cache.digests!=comparison['models']:
        raise ValueError('Models differ from main comparison')
    encoder = SemanticEncoder(cache)
    pending = []
    with Store(run/'our_build.sqlite') as source, Store(':memory:') as trial:
        source_ids = {row['interaction_id'] for row in source.list_raw(ns)}
        source.conn.backup(trial.conn)
        baseline = ns+'__compact_paired'
        variant = ns+'__compact_without_edges'
        trial.create_run(variant,ns,'vector',spec)
        retrieve = Retriever(trial,encoder,config)
        for index in protocol['questions']:
            saved = read_json(run/f'q{index:04}.json')
            original = retrieve.retrieve(baseline,saved['question'])
            if original['context']!=saved['ours']['context']:
                raise ValueError('Previously scored static context did not reproduce')
            pending.append((index,saved,original,retrieve.retrieve(variant,saved['question'])))
    predictions = []
    for i,saved,static,vector in pending:
        alternatives = {}
        for method, result in [('static',static),('vector',vector)]:
            question = saved['question']
            schema = object_schema({'answer':text(),'source_ids':{'type':'array','items':{
                'type':'string','enum':result['source_ids']}}})
            messages = [dict(role='system',content=SHORT_READER),
                        dict(role='user',content=result['context']+'\nQuestion: '+question)]
            reply = cache.chat(messages,schema,'replication_content_graph',2048,
                               temperature=comparison['answer_temperature'])
            value = json.loads(reply['message']['content'])
            if not set(value['source_ids'])<=set(result['source_ids']):
                raise ValueError('Reader cited evidence absent from its context')
            alternatives[method] = dict(response=value,receipt=cache.log[-1]['key'],
                                        tokens=result['context_tokens'],source_ids=result['source_ids'])
            if method=='static' and cache.log[-1]['key']!=saved['ours']['answer_key']:
                raise ValueError('The static branch used different generation settings')
        predictions.append(dict(index=i,question=saved['question'],**alternatives))
    sample = read_json(SOURCE)[comparison['sample_index']]
    qa_class,score = author_scorer()
    for row in predictions:
        q = sample['qa'][row['index']]
        label = qa_class(question=q['question'], category=q['category'],answer=q['answer'],
                         adversarial_answer=q.get('adversarial_answer'),evidence=q['evidence'])
        row['reference']=label.reference()
        evidence = set(q['evidence'])
        for method in protocol['arms']:
            r = row[method]
            answer = r['response']['answer']
            r['f1']=score(answer,label,False)[1]['f1']
            r['refusal']=is_refusal(answer)
            r['recall'] = len(evidence.intersection(r['source_ids']))/len(evidence) if evidence and evidence<=source_ids else None
    summary = {}
    for arm in protocol['arms']:
        rows = [r[arm] for r in predictions]
        measured = [r['recall'] for r in rows if r['recall'] is not None]
        summary[arm] = dict(f1=100*mean(r['f1'] for r in rows),refusals=sum(r['refusal'] for r in rows),
                            tokens=mean(r['tokens'] for r in rows), evidence_questions=len(measured),
                            evidence_recall=100*mean(measured) if measured else None)
    write_json(out/'scores.json',dict(summary=summary,cases=predictions,calls=cache.log,cloud_calls=0))
    print(ns,summary,flush=True)


def paired_contexts(namespace, budget_rows):
    run = ROOT/'runs'/f'opt_{namespace.replace("-","")}_paired'
    manifest = read_json(run/'manifest.json')
    config = manifest['compact_config']
    with Store(run/'memory.sqlite') as store:
        history = {r['interaction_id']:r for r in store.list_raw(namespace)}
    arms = {(r['id'],r['mode']):r for r in budget_rows if r['namespace']==namespace and r['budget']==BUDGET}
    cases = []
    for record in questions(run):
        qid = record['query_id']
        retrieval = record['retrieval']
        baseline = arms[qid,'static']
        if baseline['sources']!=retrieval['source_ids']:
            raise ValueError('Published evidence does not match budget trial')
        alternative = arms[qid,'vector']
        context,ids = source_context([{'source_ids':alternative['sources']}],history)
        actual = count_tokens(context,config['tokenizer_sha256'])
        if actual!=alternative['tokens'] or actual>BUDGET:
            raise ValueError('Alternative evidence differs from budget trial')
        cases.append((record,dict(context=context,source_ids=ids,context_tokens=actual),baseline,alternative))
    return cases, manifest


def experiment(budget_file, out):
    spec = dict(budget_file_sha256=digest(budget_file), code_sha256=digest(Path(__file__)),
                budget_tokens=BUDGET, contexts=list(NAMESPACES),temperature=0,
                model_context=4096, max_answer_tokens=384, model_calls_scope='local only',
                primary='Author word set F1 on previously evaluated answerable questions.',
                context_change='Remove the static graph and keep the same dense and lexical scores, '
                               'neighbor rules, evidence format and answer reader.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=spec:
        raise ValueError('Protocol changed; use a new result directory')
    if not protocol.exists():
        write_json(protocol,spec)
    trial = read_json(budget_file)
    cache = ModelCache(max_calls=60)
    predictions = {}
    histories = {}
    for ns in NAMESPACES:
        cases, manifest = paired_contexts(ns,trial['rows'])
        if cache.digests!=manifest['models']:
            raise ValueError('Answer model changed')
        histories[ns]=cases
        for row, alternative, _, _ in cases:
            qid,question = row['query_id'],row['question']
            value,_ = read_evidence(cache,row['retrieval'],question)
            if value!=row['answer'] or not cache.log[-1]['cached']:
                raise ValueError('Frozen reader result did not reproduce from cache')
            other,_ = read_evidence(cache,alternative,question)
            predictions[ns,qid] = value,other
        print(ns,'paired answers complete',flush=True)
    # Join references only after all answers exist.
    corpus = {s['sample_id']:s['qa'] for s in read_json(SOURCE)}
    qa_class, score = author_scorer()
    results, summary = [], {}
    for ns,cases in histories.items():
        rows = []
        for row, alternative, baseline, vector in cases:
            qid = row['query_id']
            expected = corpus[ns][int(qid[1:])]
            q = qa_class(question=expected['question'],category=expected['category'],answer=expected['answer'],
                         adversarial_answer=expected.get('adversarial_answer'),evidence=expected['evidence'])
            if row['question']!=q.question:
                raise ValueError('Question differs from reference')
            kept, removed = predictions[ns,qid]
            result = dict(id=qid,namespace=ns,question=q.question,reference=q.reference(),category=expected['category'])
            for mode,value,retrieval in [('static',kept,baseline),('vector',removed,vector)]:
                f1 = score(value['answer'],q,False)[1]['f1']
                result[mode] = dict(response=value,f1=f1,refusal=is_refusal(value['answer']),
                                    original_sources=retrieval['sources'],evidence_recall=retrieval['recall'])
            rows.append(result)
        results.extend(rows)
        differences = [r['static']['f1']-r['vector']['f1'] for r in rows]
        summary[ns] = dict(score_with_graph=100*mean(r['static']['f1'] for r in rows),
                           score_without_graph=100*mean(r['vector']['f1'] for r in rows),
                           difference=100*mean(differences), better=sum(d>0 for d in differences),
                           worse=sum(d<0 for d in differences),refusals_with_graph=sum(r['static']['refusal'] for r in rows),
                           refusals_without_graph=sum(r['vector']['refusal'] for r in rows))
        print(ns,summary[ns],flush=True)
    write_json(out/'scores.json',dict(summary=summary, cases=results, calls=cache.log,cloud_calls=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-file',type=Path,default=ROOT/'runs/evidence_budget_trial/summary.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--replication',type=Path)
    parser.add_argument('--register-only',action='store_true')
    args = parser.parse_args()
    if args.register_only:
        if args.replication is None:
            parser.error('--register-only requires --replication')
        register_replication(args.replication,args.output)
    elif args.replication:
        score_replication(args.replication,args.output)
    else:
        experiment(args.budget_file,args.output)
