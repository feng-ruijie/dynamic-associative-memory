"""Test retrieval from related earlier requests at the original evidence budget."""
import argparse
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import mean

from .budget import count_tokens
from .cli import read_json, write_json
from .config import Config
from .model_cache import ROOT, SemanticEncoder
from .public_usage_replay import fixtures
from .retrieval import Retriever, build_context
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


BOOSTS = (0.0,0.05,0.15,0.30)
CONTROL_SEED = 2026120101


def pack(scored, notes, sources, cfg):
    kept = []
    selected = []
    for mid in sorted(scored,key=lambda m:(-scored[m],m)):
        if len(kept)>=cfg.max_selected_nodes:
            break
        proposal = kept+[notes[mid]]
        context,ids = build_context(proposal,sources,layout=cfg.evidence_layout)
        if len(context.encode('utf-8'))>cfg.budget_bytes or count_tokens(context,cfg.tokenizer_sha256)>cfg.budget_tokens:
            continue
        kept,selected = proposal,ids
    return selected


def history_scores(encoder, vectors, support, request_ids, question):
    query = encoder.encode(question)
    weights = {}
    for i in request_ids:
        similarity = max(0.0,float(vectors[i] @ query))
        for rank,mid in enumerate(support[i]['shown'],1):
            weight = similarity*15/(14+rank)
            weights[mid] = max(weights.get(mid,0.0),weight)
    return weights


def run_dialogue(folder, ns, saved, routing):
    snapshot = folder/'memory.sqlite'
    checksum = digest(snapshot)
    rows = []
    histories = {r['index']:r for r in saved['support']}
    selected = {r['index']:r['routed_supports'] for r in routing['cases']}
    with Store(snapshot) as source, Store(':memory:') as store:
        source.conn.backup(store.conn)
        baseline_id = ns+'__compact_paired'
        cfg = Config(**store.get_run(baseline_id)['config'])
        if cfg.budget_tokens!=2000:
            raise ValueError('Expected a common 2000-token budget')
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        engine = Retriever(store,encoder,cfg)
        notes = {n['memory_id']:n for n in store.list_nodes(ns)}
        raw = {s['interaction_id']:s for s in store.list_raw(ns)}
        all_cfg = replace(cfg,direct_k=len(notes))
        score_run = ns+'__history_packing_score_only'
        store.create_run(score_run,ns,'static',all_cfg.to_dict())
        expanded = Retriever(store,encoder,all_cfg)
        vectors = {i:encoder.encode(r['question']) for i,r in histories.items()}
        frozen = store.state_hash(ns,baseline_id)
        for row in saved['cases']:
            if not row['gold']:
                continue
            index,q = row['index'],row['question']
            base = engine.retrieve(baseline_id,q)
            if base['source_ids']!=row['static']['sources']:
                raise ValueError('Previously measured static sources did not reproduce')
            prior_scores = {n['memory_id']:n['score'] for n in base['ranked']}
            if pack(prior_scores,notes,raw,cfg)!=base['source_ids']:
                raise ValueError('This packing implementation differs from the original within the fixed pool')
            all_scores = {n['memory_id']:n['score'] for n in expanded.retrieve(score_run,q)['ranked']}
            random = Random(f'{CONTROL_SEED}:{ns}:{index}').sample(sorted(histories),len(selected[index]))
            history_groups = {'nearest':selected[index],'random':random}
            outcomes = {}
            for group,ids in history_groups.items():
                bias = history_scores(encoder,vectors,histories,ids,q)
                pool = {mid:all_scores[mid] for mid in bias}
                pool.update(prior_scores)
                outcomes[group] = dict(candidate_notes=len(pool),new_notes=len(set(pool)-set(prior_scores)),outputs={})
                for strength in BOOSTS:
                    scored = {mid:s+strength*bias.get(mid,0.0) for mid,s in pool.items()}
                    outcomes[group]['outputs'][str(strength)] = pack(scored,notes,raw,cfg)
            rows.append(dict(index=index,question=q,static=base['source_ids'],
                             support_requests=history_groups,outcomes=outcomes,gold=row['gold']))
        if store.state_hash(ns,baseline_id)!=frozen:
            raise ValueError('Evaluation changed the frozen dialogue')
    if digest(snapshot)!=checksum or any(not r['cached'] for r in cache.log):
        raise ValueError('The experiment changed a frozen snapshot or requested inference')
    return rows


def summary(rows):
    def score(gold, ids):
        return len(set(gold)&set(ids))/len(gold)

    result = {'static':100*mean(score(r['gold'],r['static']) for r in rows)}
    for group in ('nearest','random'):
        result[group] = {}
        for boost in BOOSTS:
            key = str(boost)
            hits = [score(r['gold'],r['outcomes'][group]['outputs'][key]) for r in rows]
            result[group][key] = dict(recall=100*mean(hits),
                changes=sum(r['outcomes'][group]['outputs'][key]!=r['static'] for r in rows),
                mean_candidates=mean(r['outcomes'][group]['candidate_notes'] for r in rows))
    return result


def experiment(root, feedback, routing, out):
    prior = read_json(feedback)
    fixed = read_json(routing)
    if fixed['protocol']['prior_sha256']!=digest(feedback):
        raise ValueError('The routing report and support history come from different runs')
    spec = dict(code_sha256=digest(Path(__file__)),feedback_sha256=digest(feedback),routing_sha256=digest(routing),
                budget=2000,boosts=list(BOOSTS),random_seed=CONTROL_SEED,
                hypothesis='Earlier related requests offer candidate notes that can survive final evidence packing '
                           'more often than equally many uniformly sampled earlier requests.',
                contrast='Use the same packing and a maximum similarity-weighted reciprocal rank boost '
                         'from three earlier contexts. Keep existing static candidate scores.',
                scope='Previously explored questions. Compare the nearest and random routes and the static '
                      'control at the same budget. Select the smallest best boost on conv-26 before conv-49.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=spec:
        raise ValueError('The packing protocol changed')
    if not protocol.exists():
        write_json(protocol,spec)
    results = {}
    chosen = None
    for folder,details,_,_,_ in fixtures(root):
        ns = details['namespace']
        if prior['protocol']['inputs'][ns]['snapshot_sha256']!=digest(folder/'memory.sqlite'):
            raise ValueError('The frozen graph changed')
        rows = run_dialogue(folder,ns,prior['dialogues'][ns],fixed['dialogues'][ns])
        info = summary(rows)
        if ns=='conv-26':
            chosen = max(BOOSTS,key=lambda v:info['nearest'][str(v)]['recall'])
        if chosen is None:
            raise ValueError('Development selection must precede the second dialogue')
        results[ns] = dict(summary=info,cases=rows)
        print(ns,info,flush=True)
    write_json(out/'recall.json',dict(protocol=spec,selected_boost=chosen,dialogues=results,model_requests=0))
    print('Chosen boost:',chosen,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--feedback',type=Path,default=ROOT/'runs/public_verified_feedback/recall.json')
    parser.add_argument('--routing',type=Path,default=ROOT/'runs/public_history_routing/coverage.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.runs,args.feedback,args.routing,args.output)
