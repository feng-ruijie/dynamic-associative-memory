"""Audit whether generated content links can reach evidence outside the static pool."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

from .cli import read_json,write_json
from .config import Config
from .model_cache import ROOT,SemanticEncoder
from .public_usage_replay import fixtures
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


def adjacency(store, ns, notes, cfg):
    nearby = defaultdict(dict)
    for e in store.list_semantic_edges(ns):
        a,b = e['node_lo'],e['node_hi']
        score = float(e['semantic_score'])
        if (a not in notes or b not in notes or a==b or e.get('status','active')!='active'
                or score<cfg.semantic_threshold):
            continue
        nearby[a][b]=max(nearby[a].get(b,0),score)
        nearby[b][a]=max(nearby[b].get(a,0),score)
    capped = {m:sorted(v,key=lambda x:(-v[x],x))[:cfg.semantic_degree_cap] for m,v in nearby.items()}
    return nearby,capped


def inspect(snapshot, ns, expected_fingerprint, examples):
    if digest(snapshot)!=expected_fingerprint:
        raise ValueError('Frozen dialogue differs from scored sample')
    summary = Counter()
    rows = []
    with Store(snapshot) as store:
        rid = ns+'__compact_paired'
        cfg = Config(**store.get_run(rid)['config'])
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        engine = Retriever(store,SemanticEncoder(cache),cfg)
        notes = {r['memory_id']:set(r['source_ids']) for r in store.list_nodes(ns)
                 if r['index_status']!='rejected'}
        graph,capped = adjacency(store,ns,notes,cfg)
        frozen = store.state_hash(ns,rid)

        def sources(mids):
            return {s for mid in mids for s in notes[mid]}

        for example in examples:
            if not example['gold']:
                continue
            row = engine.retrieve(rid,example['question'])
            if row['source_ids']!=example['selected']:
                raise ValueError('The fixed context did not reproduce')
            seeds = row['seeds']
            gold = set(example['gold'])
            candidates = set(row['candidate_ids'])
            outside = gold - sources(candidates)
            missed = gold - set(row['source_ids'])
            direct = {v for s in seeds for v in capped.get(s,())}
            one_hop_paths = {n['memory_id'] for n in row['ranked']
                             if any(p['kind']=='semantic' for p in n['paths'])}
            if direct!=one_hop_paths:
                raise ValueError('Offline graph traversal did not reproduce the actual one-hop expansion')
            second = {v for m in direct for v in capped.get(m,())}
            uncapped_first = {v for s in seeds for v in graph.get(s,{})}
            uncapped_second = {v for m in uncapped_first for v in graph.get(m,{})}
            details = dict(index=example['index'],question=example['question'],missed=sorted(missed),
                           outside_candidates=sorted(outside),
                           outside_reachable_by_two_capped_hops=sorted(outside&sources(second)),
                           outside_reachable_by_one_uncapped_hop=sorted(outside&sources(uncapped_first)),
                           outside_reachable_by_two_uncapped_hops=sorted(outside&sources(uncapped_first|uncapped_second)),
                           extra_capped_candidate_notes=len(second-candidates))
            rows.append(details)
            summary['questions'] += 1
            summary['missed_source_occurrences'] += len(missed)
            summary['outside_candidates'] += len(outside)
            summary['outside_reachable_by_two_capped_hops'] += len(details['outside_reachable_by_two_capped_hops'])
            summary['outside_reachable_by_one_uncapped_hop'] += len(details['outside_reachable_by_one_uncapped_hop'])
            summary['outside_reachable_by_two_uncapped_hops'] += len(details['outside_reachable_by_two_uncapped_hops'])
            summary['extra_capped_candidate_notes'] += details['extra_capped_candidate_notes']
        if store.state_hash(ns,rid)!=frozen or any(not r['cached'] for r in cache.log):
            raise ValueError('Read-only graph traversal altered state or requested inference')
    if digest(snapshot)!=expected_fingerprint:
        raise ValueError('Snapshot changed')
    return dict(summary),rows


def experiment(root, verified, third, out):
    old = read_json(verified)
    preview = read_json(third)
    plan = dict(method_sha256=digest(Path(__file__)),input_sha256=[digest(verified),digest(third)],
                hypothesis='The same content graph can expose additional missing sources at two hops '
                           'from the real query seeds.',
                primary='Count of previously out-of-pool annotated source occurrences reachable at two hops '
                        'with the original per-node neighbor cap.',
                scope='Graph connectivity diagnostic. Reachability precedes ranking and context packing. '
                      'The no-cap arms locate topology limitations and do not measure answer quality.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The graph traversal protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    groups = []
    for folder,p,_,_,_ in fixtures(root):
        ns = p['namespace']
        examples = [dict(index=r['index'],question=r['question'],gold=r['gold'],selected=r['static']['sources'])
                    for r in old['dialogues'][ns]['cases']]
        groups.append((folder/'memory.sqlite',ns,old['protocol']['inputs'][ns]['snapshot_sha256'],examples))
    third_examples = [dict(index=r['index'],question=r['question'],gold=r['gold'],selected=r['full']['sources'])
                      for r in preview['rows']]
    groups.append((root/'official_replication_42/our_build.sqlite','conv-42',preview['snapshot_sha256'],third_examples))
    data = {}
    for snapshot,ns,expected,examples in groups:
        summary,rows = inspect(snapshot,ns,expected,examples)
        data[ns] = dict(summary=summary,cases=rows)
        print(ns,summary,flush=True)
    write_json(out/'coverage.json',dict(protocol=plan,dialogues=data,model_requests=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--verified',type=Path,default=ROOT/'runs/public_verified_feedback/recall.json')
    parser.add_argument('--third',type=Path,default=ROOT/'runs/content_link_screen_conv42/retrieval_preview.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.runs,args.verified,args.third,args.output)
