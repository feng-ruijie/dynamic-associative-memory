"""Test a fixed link-screening rule on a newly evaluated dialogue."""
import argparse
import json
from pathlib import Path
from statistics import mean

from . import content_link_screen_trial as screening
from .cli import read_json, write_json
from .config import Config
from .local_smoke import object_schema, text
from .model_cache import ModelCache, ROOT, SemanticEncoder
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer, paired, verify_response
from .reader import SHORT_READER, is_refusal
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


def prepare(run, registration):
    protocol = read_json(run/'protocol.json')
    reference = read_json(run/'scores.json')
    plan_hash = digest(run/'protocol.json')
    if (registration['benchmark_sha256']!=plan_hash or digest(SOURCE)!=protocol['source_sha256']
            or registration['screen_code_sha256']!=digest(Path(screening.__file__))
            or reference['protocol']!=protocol or reference['verified_answers']!=120):
        raise ValueError('The registered benchmark or screening rule changed')
    config = Config(**protocol['our_configuration'])
    vector_cache = OfflineEmbeddingCache(config.embedding_digest)
    encoder = SemanticEncoder(vector_cache)
    qa = read_json(SOURCE)[protocol['sample_index']]['qa']
    selected = [i for i in protocol['questions'] if qa[i]['category']!=5]
    if selected!=registration['questions']:
        raise ValueError('The test question list differs from registration')
    path = run/'our_build.sqlite'
    checksum = read_json(run/'our_build.json')['snapshot_sha256']
    if digest(path)!=checksum:
        raise ValueError('The frozen memory snapshot changed')
    rows = []
    with Store(path) as store:
        ns = protocol['namespace']
        notes = store.list_nodes(ns)
        ordered = [n['memory_id'] for n in notes]
        if ordered!=sorted(ordered):
            raise ValueError('Notes are not in the original link-construction order')
        rule = registration['rule']
        eligible = screening.candidates_for_screening(notes,encoder,ns)[rule]
        engine = Retriever(screening.ContentEdges(store,eligible),encoder,config)
        rid = ns+'__compact_paired'
        before = store.state_hash(ns,rid)
        for i in selected:
            original = read_json(run/f'q{i:04}.json')
            question = original['question']
            if question!=qa[i]['question']:
                raise ValueError('Question text differs from the public dataset')
            rows.append((i,original['ours'],question,engine.retrieve(rid,question)))
        if store.state_hash(ns,rid)!=before or any(not r['cached'] for r in vector_cache.log):
            raise ValueError('Frozen retrieval changed state or made a model request')
    link_calls = [r for r in read_json(run/'our_build_calls.json') if r['kind']=='linking']
    if len(link_calls)!=len(ordered)-1 or digest(path)!=checksum:
        raise ValueError('Construction call records do not cover every eligible note')
    keep = set(eligible)
    reduced = [record for mid,record in zip(ordered[1:],link_calls) if mid in keep]
    totals = {}
    for arm,calls in [('full',link_calls),('screened',reduced)]:
        totals[arm]=dict(requests=len(calls),prompt_tokens=sum(r['prompt_tokens'] for r in calls))
    return protocol,qa,rows,totals


def confirm(run, out):
    registration = read_json(out/'registration.json')
    protocol,qa,ready,construction = prepare(run,registration)
    reference = read_json(run/'scores.json')
    published = {r['qid']:r for r in reference['cases']}
    cache = ModelCache(max_calls=len(ready),context_length=protocol['server_context'])
    if cache.digests!=read_json(run/'inference.json')['digests']:
        raise ValueError('Local generation model changed')
    rows = []
    for i,previous,question,retrieved in ready:
        verify_response(previous,cache.digests[cache.client.model],protocol['answer_temperature'],
                        deployment_question=question)
        same = previous['context']==retrieved['context']
        if same:
            value = dict(answer=previous['answer'],source_ids=previous['actual_citations'])
            receipt = previous['answer_key']
        else:
            ids = retrieved['source_ids']
            schema = object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ids}}})
            messages = [dict(role='system',content=SHORT_READER),
                        dict(role='user',content=retrieved['context']+'\nQuestion: '+question)]
            response = cache.chat(messages,schema,'content_screen_confirmation',2048,
                                  temperature=protocol['answer_temperature'])
            value = json.loads(response['message']['content'])
            if not set(value['source_ids'])<=set(ids):
                raise ValueError('Reader cited a source absent from the context')
            receipt = cache.log[-1]['key']
        rows.append(dict(index=i,question=question,same_prompt=same,answer=value['answer'],receipt=receipt,
                         context_hash=retrieved['context_hash'],sources=retrieved['source_ids']))
    label_type,score = author_scorer()
    for row in rows:
        i = row['index']
        item = qa[i]
        label = label_type(question=item['question'],category=item['category'],answer=item['answer'],evidence=item['evidence'])
        f1 = score(row['answer'],label,False)[1]['f1']
        original = published[f'q{i:04}']['ours']
        row.update(category=item['category'],author=dict(f1=original['f1']),
                   screened=dict(f1=f1),refusal=is_refusal(row['answer']))
    totals = dict(full_f1=100*mean(r['author']['f1'] for r in rows),screened_f1=100*mean(r['screened']['f1'] for r in rows),
                  changed_prompts=sum(not r['same_prompt'] for r in rows),screened_refusals=sum(r['refusal'] for r in rows),
                  construction=construction,paired_effect=paired(rows,'screened',{1,2,3,4}))
    write_json(out/'scores.json',dict(registration=registration,summary=totals,cases=rows,calls=cache.log,cloud_calls=0))
    print(protocol['namespace'],totals,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_replication_42')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/content_link_screen_conv42')
    args = parser.parse_args()
    confirm(args.run,args.output)
