"""Test broader raw-turn adjacency against an equal-size score-based expansion."""
import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean

from .cli import read_json,write_json
from .config import Config
from .evidence import include_adjacent
from .model_cache import ROOT,SemanticEncoder
from .public_history_packing_trial import pack
from .public_usage_replay import fixtures
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


MAX_EXTRA = 16
ARMS = ('original','global_expansion','adjacent_expansion','adjacent_boost')


def examples(root, feedback, preview):
    prior = read_json(feedback)
    for folder,p,_,_,_ in fixtures(root):
        ns = p['namespace']
        rows = [dict(index=r['index'],question=r['question'],gold=r['gold'],selected=r['static']['sources'])
                for r in prior['dialogues'][ns]['cases']]
        yield ns,folder/'memory.sqlite',prior['protocol']['inputs'][ns]['snapshot_sha256'],rows
    third = read_json(preview)
    rows = [dict(index=r['index'],question=r['question'],gold=r['gold'],selected=r['full']['sources'])
            for r in third['rows']]
    yield 'conv-42',root/'official_replication_42/our_build.sqlite',third['snapshot_sha256'],rows


def compare(ns, snapshot, checksum, cases):
    if digest(snapshot)!=checksum:
        raise ValueError('The registered memory has changed')
    results = []
    with Store(snapshot) as source, Store(':memory:') as store:
        source.conn.backup(store.conn)
        rid = ns+'__compact_paired'
        cfg = Config(**store.get_run(rid)['config'])
        if cfg.budget_tokens!=2000:
            raise ValueError('The original retrieval cap has changed')
        wide = replace(cfg,direct_k=len(store.list_nodes(ns)))
        wide_id = ns+'__adjacency_score_only'
        store.create_run(wide_id,ns,'static',wide.to_dict())
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        narrow = Retriever(store,encoder,cfg)
        broad = Retriever(store,encoder,wide)
        notes = {n['memory_id']:n for n in store.list_nodes(ns) if n['index_status']!='rejected'}
        raw = {r['interaction_id']:r for r in store.list_raw(ns)}
        frozen = store.state_hash(ns,rid)
        for case in cases:
            q = case['question']
            result = narrow.retrieve(rid,q)
            if result['source_ids']!=case['selected']:
                raise ValueError('The scored original did not reproduce')
            initial = {r['memory_id']:r['score'] for r in result['ranked']}
            all_scores = {r['memory_id']:r['score'] for r in broad.retrieve(wide_id,q)['ranked']}
            proposals = include_adjacent([dict(r,paths=list(r['paths'])) for r in result['ranked']],
                                         notes,raw,result['selected_ids'])
            neighbors = [r for r in proposals if r['memory_id'] not in initial][:MAX_EXTRA]
            external = sorted(set(all_scores)-set(initial),key=lambda m:(-all_scores[m],m))[:len(neighbors)]
            added = {r['memory_id']:r['score'] for r in neighbors}
            if len(added)!=len(external):
                raise ValueError('The additional candidate counts did not match')
            pools = {
                'original':initial,
                'global_expansion':{**initial,**{m:all_scores[m] for m in external}},
                'adjacent_expansion':{**initial,**{m:all_scores[m] for m in added}},
                'adjacent_boost':{**initial,**{m:max(all_scores[m],rank) for m,rank in added.items()}},
            }
            selected = {arm:pack(scores,notes,raw,cfg) for arm,scores in pools.items()}
            if selected['original']!=result['source_ids']:
                raise ValueError('Original score-based packing changed')
            gold = set(case['gold'])
            arms = {}
            for arm,ids in selected.items():
                seen = set(ids)
                candidate_sources = {s for m in pools[arm] for s in notes[m]['source_ids']}
                arms[arm] = dict(sources=ids,recall=len(gold&seen)/len(gold) if gold else None,
                                 candidate_recall=len(gold&candidate_sources)/len(gold) if gold else None,
                                 complete=gold<=seen if gold else None)
            results.append(dict(index=case['index'],question=q,gold=case['gold'],
                                additional_candidates=len(added),arms=arms))
        if store.state_hash(ns,rid)!=frozen or any(not r['cached'] for r in cache.log):
            raise ValueError('The experimental replay changed state or requested inference')
    if digest(snapshot)!=checksum:
        raise ValueError('The frozen graph changed')
    labeled = [r for r in results if r['gold']]
    summary = {a:dict(recall=100*mean(r['arms'][a]['recall'] for r in labeled),
                      candidate_recall=100*mean(r['arms'][a]['candidate_recall'] for r in labeled),
                      complete=100*mean(r['arms'][a]['complete'] for r in labeled),
                      changes=sum(r['arms'][a]['sources']!=r['arms']['original']['sources'] for r in results))
               for a in ARMS}
    return dict(annotated=len(labeled),questions=len(results),mean_extra=mean(r['additional_candidates'] for r in results),
                arms=summary),results


def run(root, out):
    feedback = root/'public_verified_feedback/recall.json'
    preview = root/'content_link_screen_conv42/retrieval_preview.json'
    inputs = list(examples(root,feedback,preview))
    plan = dict(code_sha256=digest(Path(__file__)),inputs_sha256=[digest(feedback),digest(preview)],
                budget=2000,extra_cap=MAX_EXTRA,arms=list(ARMS),
                hypothesis='Adjoining original turns to every selected source recovers more evidence than '
                           'adding the same number of next-highest global notes.',
                primary='Paired evidence recall after 2000-token packing, with candidate recall reported separately.',
                scope='Previously examined dialogue snapshots. Use the original within-session adjacency rule '
                      'with all selected notes as anchors. Only newly offered candidates may receive an adjacency boost.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The adjacency protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    data = {}
    for group in inputs:
        summary,rows = compare(*group)
        data[group[0]]=dict(summary=summary,cases=rows)
        print(group[0],summary,flush=True)
    write_json(out/'recall.json',dict(protocol=plan,dialogues=data,model_requests=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(args.runs,args.output)
