"""Test real screened construction on a new dialogue before completing its full control."""
import argparse
from pathlib import Path
from random import Random
from shutil import copyfile
from statistics import mean

import numpy as np

from .cli import read_json,write_json
from .config import Config
from .content_link_screen_trial import candidates_for_screening
from .formation import form_retained_notes,link_memories
from .fresh_question_trial import normalize
from .model_cache import ModelCache,ROOT,SemanticEncoder
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer
from .official_replication import raw_history
from .retrieval import Retriever
from .screened_graph_rebuild import ScreenedLinkRequests
from .seeded_budget_trial import SEEDS,check_reply,payload
from .store import Store
from .usage_data import digest


NAMESPACE = 'conv-50'
SAMPLE_SEED = 2026120152
RESPONSE_ORDER_SEED = 2026120153
RULE = 'entity_half'
ARMS = ('screened','full')


def register(out):
    corpus = read_json(SOURCE)
    sample = next(s for s in corpus if s['sample_id']==NAMESPACE)
    rng = Random(SAMPLE_SEED)
    seen = set()
    ids = []
    for category in (1,2,4):
        pool = []
        for i,q in enumerate(sample['qa']):
            key = normalize(q['question'])
            if q['category']==category and key not in seen:
                seen.add(key)
                pool.append(i)
        ids.extend(rng.sample(pool,8))
    previous = ROOT/'runs/official_replication_42/protocol.json'
    base = read_json(previous)
    source = raw_history(sample)
    registration = dict(code_sha256=digest(Path(__file__)),reference_protocol_sha256=digest(previous),
                        source_sha256=digest(SOURCE),namespace=NAMESPACE,questions=sorted(ids),
                        raw_turns=len(source['namespaces'][0]['raw_interactions']),seed=SAMPLE_SEED,
                        response_order_seed=RESPONSE_ORDER_SEED,decoder_seeds=list(SEEDS),rule=RULE,arms=list(ARMS),
                        model_digests=base['models'],config=base['our_configuration'],
                        temperature=base['answer_temperature'],server_context=base['server_context'],
                        hypothesis='The registered entity-first half-link rule reduces actual construction requests '
                                   'and preserves most paired answer F1 on a dialogue not used in the earlier trials.',
                        primary='Paired mean F1 over 24 answerable questions, eight each from categories 1, 2 and 4.',
                        scope='The full-graph control is built after screening. Both graphs reuse exactly the '
                              'same notes and all retained edge-generation responses. Report logical cold cost and '
                              'new requests in the current phase separately.')
    out.mkdir(parents=True,exist_ok=True)
    fixed = out/'protocol.json'
    history = out/'system.json'
    for path,value in [(fixed,registration),(history,source)]:
        if path.exists() and read_json(path)!=value:
            raise ValueError(f'Frozen experimental input changed: {path}')
        if not path.exists():
            write_json(path,value)
    return registration,sample['qa'],source


def cache_for(plan, max_calls, context_length=4096):
    cache = ModelCache(max_calls=max_calls,context_length=context_length)
    if cache.digests!=plan['model_digests']:
        raise ValueError('Local model digests changed')
    return cache


def build_notes(out, plan, history):
    snapshot = out/'retained_notes.sqlite'
    manifest = out/'retained_notes.json'
    if manifest.is_file():
        if digest(snapshot)!=read_json(manifest)['snapshot_sha256']:
            raise ValueError('Completed note snapshot changed')
        return snapshot
    cache = cache_for(plan,500)
    with Store(snapshot) as store:
        formation = form_retained_notes(store,cache,history)
        notes = store.list_nodes(NAMESPACE)
        raw = store.list_raw(NAMESPACE)
        if len(raw)!=plan['raw_turns'] or len(notes)!=len(raw):
            raise ValueError('The source-bearing note count differs from the registered history')
    write_json(manifest,dict(snapshot_sha256=digest(snapshot),formation=formation,calls=cache.log))
    return snapshot


def build_arm(out, plan, notes_path, name):
    db = out/(name+'.sqlite')
    proof = out/(name+'_build.json')
    if proof.is_file():
        if digest(db)!=read_json(proof)['snapshot_sha256']:
            raise ValueError('Completed graph snapshot changed')
        return db
    if not db.exists():
        tmp = db.with_suffix('.tmp')
        copyfile(notes_path,tmp)
        tmp.replace(db)
    cache = cache_for(plan,2400)
    encoder = SemanticEncoder(cache)
    with Store(notes_path) as notes_before, Store(db) as store:
        originals = notes_before.list_nodes(NAMESPACE)
        if store.list_nodes(NAMESPACE)!=originals or store.list_raw(NAMESPACE)!=notes_before.list_raw(NAMESPACE):
            raise ValueError('The paired arms use different source-bearing notes')
        keep = candidates_for_screening(originals,encoder,NAMESPACE)[RULE]
        requests = ScreenedLinkRequests(cache,keep) if name=='screened' else cache
        made = link_memories(store,requests,encoder,[NAMESPACE])
        if name=='screened' and (len(requests.decisions)!=len(originals)-1
                                 or sum(x['kept'] for x in requests.decisions)!=len(keep)):
            raise ValueError('The real linker skipped a different set of notes')
        store.create_run(NAMESPACE+'__cold_pair',NAMESPACE,'static',plan['config'])
    links = [x for x in cache.log if x['kind']=='linking']
    if len(links)!=(len(keep) if name=='screened' else len(originals)-1):
        raise ValueError('Link-generation workload differs from the registered rule')
    write_json(proof,dict(snapshot_sha256=digest(db),edges=made[NAMESPACE],kept=keep,
                         link_calls=len(links),fresh_link_calls=sum(not x['cached'] for x in links),
                         link_input_tokens=sum(x['prompt_tokens'] for x in links),calls=cache.log))
    return db


def verify_arms(out, snapshots):
    proof = {a:read_json(out/(a+'_build.json')) for a in ARMS}
    retained = set(proof['screened']['kept'])
    with Store(snapshots['full']) as full, Store(snapshots['screened']) as screened:
        expected = [e for e in full.list_semantic_edges(NAMESPACE) if e['node_hi'] in retained]
        if expected!=screened.list_semantic_edges(NAMESPACE):
            raise ValueError('The screened graph does not exactly match the retained full-graph decisions')
        ids = [n['memory_id'] for n in full.list_nodes(NAMESPACE)][1:]
    all_calls = [r for r in proof['full']['calls'] if r['kind']=='linking']
    used = [r['key'] for m,r in zip(ids,all_calls) if m in retained]
    if used!=[r['key'] for r in proof['screened']['calls'] if r['kind']=='linking']:
        raise ValueError('Retained decisions differ between paired arms')
    return proof


def score(out, plan, qa, snapshots, proof):
    if (out/'scores.json').exists():
        previous = read_json(out/'scores.json')
        if previous['protocol']!=plan:
            raise ValueError('Existing scores use a different registration')
        print(previous['summary'],flush=True)
        return
    embed = cache_for(plan,1800)
    config = Config(**plan['config'])
    retrievals = {}
    encoder = SemanticEncoder(embed)
    for arm,path in snapshots.items():
        original = digest(path)
        with Store(path) as store:
            rid = NAMESPACE+'__cold_pair'
            state = store.state_hash(NAMESPACE,rid)
            engine = Retriever(store,encoder,config)
            retrievals[arm] = {i:engine.retrieve(rid,qa[i]['question']) for i in plan['questions']}
            if store.state_hash(NAMESPACE,rid)!=state:
                raise ValueError('Evaluation modified a graph')
        if digest(path)!=original or proof[arm]['snapshot_sha256']!=original:
            raise ValueError('Snapshot changed during retrieval')
    cache = cache_for(plan,len(plan['questions'])*len(ARMS)*len(SEEDS),plan['server_context'])
    rng = Random(RESPONSE_ORDER_SEED)
    rows = []
    for i in plan['questions']:
        q = qa[i]['question']
        for seed in SEEDS:
            order = list(ARMS)
            rng.shuffle(order)
            answers = {}
            for arm in order:
                result = retrievals[arm][i]
                ids = result['source_ids']
                request = payload(cache,result['context'],q,ids,plan['temperature'],2048,seed,config.tokenizer_sha256)
                key = dict(backend='ollama_seeded_chat',request=request,model_digest=cache.digests[cache.client.model])
                raw = cache.request('cold_screened_reader',key,lambda:cache.client._request('/api/chat',request))
                value = check_reply(cache,raw,ids)
                answers[arm]=dict(answer=value['answer'],citations=value['source_ids'],
                    receipt=cache.log[-1]['key'],sources=ids,context_hash=result['context_hash'])
            rows.append(dict(index=i,seed=seed,question=q,arms=answers))
        print(NAMESPACE,f'q{i:04}: both arms complete',flush=True)
    qa_class,scorer = author_scorer()
    for row in rows:
        q = qa[row['index']]
        label = qa_class(question=q['question'],answer=q['answer'],category=q['category'],evidence=q['evidence'])
        for answer in row['arms'].values():
            answer['f1']=scorer(answer['answer'],label,False)[1]['f1']
    delta = [mean(row['arms']['screened']['f1']-row['arms']['full']['f1'] for row in rows if row['index']==i)
             for i in plan['questions']]
    sampled = np.random.default_rng(42).choice(delta,(10000,len(delta)),replace=True).mean(axis=1)
    summary = dict(questions=len(plan['questions']),seeded_repetitions=len(SEEDS),
                   f1={a:100*mean(r['arms'][a]['f1'] for r in rows) for a in ARMS},
                   paired_f1_delta=100*mean(delta),question_interval=[100*float(x) for x in np.quantile(sampled,[.025,.975])],
                   identical_contexts=sum(retrievals['full'][i]['context_hash']==retrievals['screened'][i]['context_hash']
                                          for i in plan['questions']),
                   construction={a:{k:proof[a][k] for k in ('edges','link_calls','fresh_link_calls','link_input_tokens')}
                                 for a in ARMS})
    write_json(out/'scores.json',dict(protocol=plan,summary=summary,cases=rows,embedding_calls=embed.log,
                                     generation_calls=cache.log,cloud_calls=0))
    print(summary,flush=True)


def main(out, prepare_only):
    plan,qa,history = register(out)
    print(NAMESPACE,plan['raw_turns'],'raw turns and',len(plan['questions']),'registered questions',flush=True)
    if prepare_only:
        return
    notes = build_notes(out,plan,history)
    snapshots = {name:build_arm(out,plan,notes,name) for name in ARMS}
    proof = verify_arms(out,snapshots)
    score(out,plan,qa,snapshots,proof)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    args = p.parse_args()
    main(args.output,args.prepare_only)
