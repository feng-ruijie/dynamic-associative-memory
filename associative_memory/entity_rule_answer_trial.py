"""Score the fixed entity-rule graph with the same local answer model."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

from . import entity_rule_graph_trial as graph_trial
from .budget import count_tokens
from .cli import read_json, write_json
from .evidence import source_context
from .local_smoke import object_schema, text
from .model_cache import ModelCache, ROOT
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer, paired, verify_response
from .reader import SHORT_READER, is_refusal
from .store import Store
from .usage_data import digest


def prepare(run, graph_path):
    report = read_json(graph_path)
    if report['protocol']['code_sha256']!=digest(Path(graph_trial.__file__)):
        raise ValueError('The retrieval rule implementation changed')
    control = report['dialogues']['conv-30']['summary']['arms']
    # This choice uses only the development dialogue and the number of rule edges.
    chosen = max(graph_trial.RULES,key=lambda a:(control[a]['recall'],-control[a]['edges']))
    public = read_json(run/'protocol.json')
    scored = read_json(run/'scores.json')
    ns = public['namespace']
    snapshot = run/'our_build.sqlite'
    sha = digest(snapshot)
    if (digest(SOURCE)!=public['source_sha256'] or scored['protocol']!=public or scored['verified_answers']!=120
            or sha!=report['protocol']['snapshot_sha256'][ns]):
        raise ValueError('Expected the verified original comparison and its frozen graph')
    cases = report['dialogues'][ns]['cases']
    indices = [int(r['id'][1:]) for r in cases]
    lookup = {r['qid']:r for r in scored['cases'] if r['category']!=5}
    if len(indices)!=32 or len(set(indices))!=32 or {r['id'] for r in cases}!=set(lookup):
        raise ValueError('Expected the same 32 answerable questions')
    spec = dict(benchmark_sha256=digest(run/'protocol.json'),source_scores_sha256=digest(run/'scores.json'),
                rules_result_sha256=digest(graph_path),code_sha256=digest(Path(__file__)),namespace=ns,
                rule=chosen,indices=indices,selection='Highest evidence recall on conv-30, then fewer rule edges.',
                contrast='Entity rule graph versus generated graph. Exact same reader, budget and generation settings.',
                primary='Paired word-set F1. Reuse an earlier answer only when the complete context is identical.')
    rows = []
    fingerprint = public['our_configuration']['tokenizer_sha256']
    with Store(snapshot) as store:
        raw = {r['interaction_id']:r for r in store.list_raw(ns)}
        for row in cases:
            qid = row['id']
            if row['question']!=lookup[qid]['question']:
                raise ValueError('Question text changed')
            selected = row['arms'][chosen]
            context,ids = source_context([dict(source_ids=selected['sources'])],raw)
            if (ids!=selected['sources'] or sha256(context.encode('utf-8')).hexdigest()!=selected['context_hash']
                    or count_tokens(context,fingerprint)!=selected['tokens']):
                raise ValueError('The rule context did not reproduce')
            saved = read_json(run/(qid+'.json'))
            previous = saved['ours']
            if sha256(previous['context'].encode('utf-8')).hexdigest()!=row['arms']['generated']['context_hash']:
                raise ValueError('Generated graph control differs from the scored context')
            rows.append((int(qid[1:]),row['question'],previous,context,ids,lookup[qid]))
    if digest(snapshot)!=sha:
        raise ValueError('Reading the evaluation graph changed its snapshot')
    return public,spec,rows,report['dialogues'][ns]['summary']


def experiment(run, graph, out):
    public,registration,ready,retrieval = prepare(run,graph)
    out.mkdir(parents=True,exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed)!=registration:
        raise ValueError('The registered answer comparison changed')
    if not fixed.exists():
        write_json(fixed,registration)
    cache = ModelCache(max_calls=len(ready),context_length=public['server_context'])
    if cache.digests!=read_json(run/'inference.json')['digests']:
        raise ValueError('Local generation or embedding model changed')
    answers = []
    for i,question,previous,context,ids,scored in ready:
        verify_response(previous,cache.digests[cache.client.model],public['answer_temperature'],
                        deployment_question=question)
        same = context==previous['context']
        if same:
            answer = previous['answer']
            citations = previous['actual_citations']
            receipt = previous['answer_key']
        else:
            schema = object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ids}}})
            messages = [dict(role='system',content=SHORT_READER),
                        dict(role='user',content=context+'\nQuestion: '+question)]
            reply = cache.chat(messages,schema,'entity_rule_reader',2048,temperature=public['answer_temperature'])
            value = json.loads(reply['message']['content'])
            answer,citations = value['answer'],value['source_ids']
            receipt = cache.log[-1]['key']
        if not set(citations)<=set(ids):
            raise ValueError('Answer cited a turn absent from its context')
        answers.append(dict(index=i,question=question,same_context=same,answer=answer,citations=citations,
                            source_ids=ids,receipt=receipt,category=scored['category'],author=dict(f1=scored['ours']['f1'])))
    qa = read_json(SOURCE)[public['sample_index']]['qa']
    qa_class, score = author_scorer()
    for row in answers:
        q = qa[row['index']]
        if q['question']!=row['question']:
            raise ValueError('Question differs from the frozen corpus')
        label = qa_class(question=q['question'],answer=q['answer'],category=q['category'],evidence=q['evidence'])
        row.update(rule=dict(f1=score(row['answer'],label,False)[1]['f1']),refusal=is_refusal(row['answer']),
                   reference=label.reference())
    totals = dict(generated_f1=100*mean(r['author']['f1'] for r in answers),
                  rule_f1=100*mean(r['rule']['f1'] for r in answers),
                  same_context=sum(r['same_context'] for r in answers),refusals=sum(r['refusal'] for r in answers),
                  new_reader_requests=sum(not c['cached'] for c in cache.log),paired=paired(answers,'rule',{1,2,3,4}))
    write_json(out/'scores.json',dict(protocol=registration,retrieval=retrieval,summary=totals,
                                     cases=answers,calls=cache.log,cloud_calls=0))
    print(registration['namespace'],registration['rule'],totals,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_replication_49')
    parser.add_argument('--graph',type=Path,default=ROOT/'runs/entity_rule_graph_trial/recall.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.run,args.graph,args.output)
