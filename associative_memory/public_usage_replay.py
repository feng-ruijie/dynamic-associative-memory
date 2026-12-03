"""Measure simulated usage feedback on full public dialogue memories."""
import argparse
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import mean

from .blind_choice_trial import normalized
from .cli import read_json, write_json
from .config import Config
from .model_cache import ROOT, SemanticEncoder
from .official_pilot import SOURCE
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache
from .usage_study import FrozenEdges


SUPPORT_CAPS = (2,6,40)
ORDERS = ('dataset','shuffle')
SEED = 2026112208


def fixtures(root):
    corpus = read_json(SOURCE)
    fresh = read_json(root/'fresh_question_trial/protocol.json')
    groups = (
        (root/'official_pilot_40',None),
        (root/'official_replication_49',fresh['questions']),
    )
    for run,test_ids in groups:
        protocol = read_json(run/'protocol.json')
        scores = read_json(run/'scores.json')
        if scores['verified_answers']!=120 or scores['protocol']!=protocol:
            raise ValueError('Expected a verified dialogue benchmark')
        if digest(SOURCE)!=protocol['source_sha256']:
            raise ValueError('The registered corpus changed')
        sample = corpus[protocol['sample_index']]
        if sample['sample_id']!=protocol['namespace']:
            raise ValueError('Dialogue identity changed')
        qa = sample['qa']
        history = [i for i in protocol['questions'] if qa[i]['category']!=5]
        if test_ids is None:
            test_ids = [int(id[1:]) for id in protocol['previous_questions_excluded']]
        elif fresh['public_protocol_sha256']!=digest(run/'protocol.json'):
            raise ValueError('The fresh sample is from a different dialogue')
        seen = {normalized(qa[i]['question']) for i in history}
        if set(history)&set(test_ids) or any(normalized(qa[i]['question']) in seen for i in test_ids):
            raise ValueError('A held-out request occurs in the feedback history')
        if len(history)!=32 or len(set(test_ids))!=len(test_ids) or not test_ids:
            raise ValueError('Unexpected support or evaluation sample')
        yield run,protocol,qa,history,test_ids


def run_dialogue(folder, protocol, qa, history, test_ids):
    ns = protocol['namespace']
    snapshot = folder/'memory.sqlite'
    checksum = digest(snapshot)
    pending, traces = [], []
    with Store(snapshot) as source, Store(':memory:') as store:
        source.conn.backup(store.conn)
        old_rid = ns+'__compact_paired'
        cfg = Config(**store.get_run(old_rid)['config'])
        if cfg.budget_tokens!=2000 or cfg.max_selected_nodes!=40:
            raise ValueError('The long dialogue profile differs from the registered test')
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        ranker = Retriever(store,encoder,cfg)
        source_ids = {r['interaction_id'] for r in store.list_raw(ns)}
        snapshots = {}
        for order in ORDERS:
            support = list(history)
            if order=='shuffle':
                Random(f'{SEED}:{ns}').shuffle(support)
            for cap in SUPPORT_CAPS:
                settings = replace(cfg,max_selected_nodes=cap)
                rid = f'{ns}__public_feedback_{order}_{cap}'
                store.create_run(rid,ns,'dynamic',settings.to_dict())
                trainer = Retriever(store,encoder,settings)
                lengths = []
                for i in support:
                    result = trainer.retrieve(rid,qa[i]['question'])
                    store.record_event(rid,dict(result,phase='support',event_id=f'q{i:04}'))
                    lengths.append(len(result['selected_ids']))
                edges = store.list_usage_edges(rid)
                snapshots[order,cap] = edges
                traces.append(dict(order=order,cap=cap,history=support,edges=len(edges),mean_support_notes=mean(lengths),
                                   max_weight=max((e['weight'] for e in edges),default=0.0)))
        evaluation = ns+'__public_history_eval'
        store.create_run(evaluation,ns,'dynamic',cfg.to_dict())
        frozen = store.state_hash(ns,evaluation)
        for i in test_ids:
            q = qa[i]['question']
            static = ranker.retrieve(old_rid,q)
            if ranker.retrieve(evaluation,q)['context']!=static['context']:
                raise ValueError('The empty-history model differs from the static control')
            for (order,cap),edges in snapshots.items():
                adapted = Retriever(FrozenEdges(store,evaluation,edges),encoder,cfg).retrieve(evaluation,q)
                if adapted['context_tokens']>cfg.budget_tokens:
                    raise ValueError('A feedback arm exceeded the shared context budget')
                values = dict(index=i,question=q,order=order,cap=cap,
                              static=dict(sources=static['source_ids'],tokens=static['context_tokens']),
                              dynamic=dict(sources=adapted['source_ids'],tokens=adapted['context_tokens']))
                pending.append(values)
        if store.state_hash(ns,evaluation)!=frozen:
            raise ValueError('Held-out queries altered learned state')
    if digest(snapshot)!=checksum or any(not r['cached'] for r in cache.log):
        raise ValueError('Offline replay changed the original memory or requested inference')
    for row in pending:
        q = qa[row['index']]
        gold = set(q.get('evidence') or [])
        valid = bool(gold) and gold<=source_ids
        row.update(category=q['category'],gold=sorted(gold) if valid else [])
        for arm in ('static','dynamic'):
            seen = set(row[arm]['sources'])
            row[arm].update(recall=len(gold&seen)/len(gold) if valid else None,
                            complete=gold<=seen if valid else None)
    return traces,pending


def summarize(rows):
    results = {}
    for order in ORDERS:
        results[order] = {}
        for cap in SUPPORT_CAPS:
            cells = [r for r in rows if r['order']==order and r['cap']==cap]
            annotated = [r for r in cells if r['gold']]
            deltas = [r['dynamic']['recall']-r['static']['recall'] for r in annotated]
            results[order][str(cap)] = dict(questions=len(cells),annotated=len(annotated),
                context_changed=sum(r['static']['sources']!=r['dynamic']['sources'] for r in cells),
                evidence_delta_points=100*mean(deltas),
                static_recall=100*mean(r['static']['recall'] for r in annotated),
                dynamic_recall=100*mean(r['dynamic']['recall'] for r in annotated),
                static_complete=100*mean(r['static']['complete'] for r in annotated),
                dynamic_complete=100*mean(r['dynamic']['complete'] for r in annotated))
    return results


def experiment(root, output):
    groups = list(fixtures(root))
    fixed = dict(code_sha256=digest(Path(__file__)),source_sha256=digest(SOURCE),seed=SEED,
                 support_caps=list(SUPPORT_CAPS),orders=list(ORDERS),budget=2000,
                 samples={p['namespace']:dict(
                     benchmark_sha256=digest(f/'protocol.json'),support=old,evaluation=new)
                     for f,p,_,old,new in groups},
                 scope='The full dialogue is fixed before post-dialogue use. Use answerable historical questions '
                       'without their labels as simulated feedback. The other questions run read-only.')
    output.mkdir(parents=True,exist_ok=True)
    registry = output/'protocol.json'
    if registry.exists() and read_json(registry)!=fixed:
        raise ValueError('The public usage protocol changed')
    if not registry.exists():
        write_json(registry,fixed)
    data = {}
    for group in groups:
        ns = group[1]['namespace']
        traces,cases = run_dialogue(*group)
        results = summarize(cases)
        data[ns] = dict(summary=results,support_traces=traces,cases=cases)
        print(ns,{order:{k:(v['context_changed'],round(v['evidence_delta_points'],2)) for k,v in cells.items()}
                  for order,cells in results.items()},flush=True)
    write_json(output/'recall.json',dict(protocol=fixed,model_requests=0,dialogues=data))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.runs,args.output)
