"""Test whether redundant evidence crowds out useful usage-linked candidates."""
import argparse
from pathlib import Path
from statistics import mean

from .budget import count_tokens
from .cli import read_json, write_json
from .config import Config
from .model_cache import ROOT, SemanticEncoder
from .retrieval import build_context
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache
from .usage_report import metrics, paired


PENALTIES = (0.0,0.05,0.10,0.20,0.35)
MODES = ('static','dynamic')


def pack(ranked, notes, sources, similarities, cfg, penalty):
    base = {r['memory_id']:r['score'] for r in ranked}
    remaining = set(base)
    ids = []
    context, raw_ids = '', []
    while remaining and len(ids)<cfg.max_selected_nodes:
        def score(mid):
            redundancy = max((similarities[mid,n] for n in ids),default=0.0)
            return base[mid]-penalty*redundancy

        mid = min(remaining,key=lambda mid:(-score(mid),mid))
        remaining.remove(mid)
        candidate, included = build_context([notes[n] for n in [*ids,mid]],sources,layout=cfg.evidence_layout)
        if len(candidate.encode('utf-8'))>cfg.budget_bytes or count_tokens(candidate,cfg.tokenizer_sha256)>cfg.budget_tokens:
            continue
        ids.append(mid)
        context,raw_ids = candidate,included
    return ids, context, raw_ids


def prepare(run, rows, cfg):
    cache = OfflineEmbeddingCache(cfg.embedding_digest)
    encoder = SemanticEncoder(cache)
    bundles = {}
    # Reconstruct only the graph built by the automated system.
    with Store(run/'automatic.sqlite') as db:
        for ns in sorted({r['scenario'] for r in rows}):
            notes = {n['memory_id']:n for n in db.list_nodes(ns)}
            sources = {r['interaction_id']:r for r in db.list_raw(ns)}
            ids = sorted(notes)
            vectors = encoder.encode_many([notes[n]['content'] for n in ids])
            cosine = vectors @ vectors.T
            similarities = {(a,b):max(float(cosine[i,j]),0.0) for i,a in enumerate(ids)
                            for j,b in enumerate(ids)}
            bundles[ns] = notes,sources,similarities
    return bundles


def outcomes(rows, bundles, cfg, penalty):
    outputs = []
    for case in rows:
        notes,sources,similarities = bundles[case['scenario']]
        selected,context,raw_ids = pack(case['ranked'],notes,sources,similarities,cfg,penalty)
        if penalty==0 and (selected!=case['selected_ids'] or context!=case['context']):
            raise ValueError('The zero-penalty arm must reproduce baseline packing')
        gold = set(case['gold_sources'])
        needed = gold.intersection(raw_ids)
        keys = ('id','scenario','order','split','condition','method','question','gold_sources')
        outputs.append(dict(**{k:case[k] for k in keys},selected_ids=selected, source_ids=raw_ids,
                            source_recall=len(needed)/len(gold),complete=int(needed==gold)))
    return outputs


def summarize(rows):
    return dict(methods={mode:metrics([r for r in rows if r['method']==mode]) for mode in MODES},
                dynamic_minus_static=paired(rows))


def experiment(run, output):
    protocol = read_json(run/'protocol.json')
    config = Config(**protocol['configuration'])
    hashes = read_json(run/'summary.json')['files']
    if digest(run/'protocol.json')!=hashes['protocol.json'] or digest(run/'retrieval.json')!=hashes['retrieval.json']:
        raise ValueError('Frozen protocol or ranking was modified')
    rows = [r for r in read_json(run/'retrieval.json') if r['graph']=='automatic' and r['method'] in MODES]
    pre = digest(run/'automatic.sqlite')
    bundles = prepare(run,rows,config)
    dev = [r for r in rows if r['split']=='dev']
    grid = {p:summarize(outcomes(dev,bundles,config,p)) for p in PENALTIES}
    chosen = max(PENALTIES,key=lambda p:(mean(v['recall'] for v in grid[p]['methods'].values()),-p))
    test = [r for r in rows if r['split']=='test']
    baseline = outcomes(test,bundles,config,0)
    selected = outcomes(test,bundles,config,chosen)
    if digest(run/'automatic.sqlite')!=pre:
        raise ValueError('The frozen memory snapshot changed')
    information = dict(protocol=hashes['protocol.json'],retrieval=hashes['retrieval.json'],snapshot=pre,
                       method_hash=digest(Path(__file__)), penalty_grid=PENALTIES,
                       method='Subtract a fixed penalty times maximum positive raw-text similarity to already selected notes.',
                       fitting='Choose the higher mean dev evidence recall across static and dynamic. Ties choose the smaller penalty.',
                       previous_seen_test=True,model_requests=0,selected_penalty=chosen)
    report = dict(protocol=information,development=grid,
                  test_baseline=summarize(baseline),test_with_penalty=summarize(selected),
                  test_cases=selected)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,report)
    print('Selected penalty:',chosen,flush=True)
    for name in ('test_baseline','test_with_penalty'):
        print(name,{arm:report[name]['methods'][arm]['recall'] for arm in MODES},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/usage_final/paired')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.run,args.output)
