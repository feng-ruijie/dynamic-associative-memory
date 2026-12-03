"""Compare related history, unrelated history and global expansion with one selector."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import mean

from .budget import count_tokens
from .cli import read_json,write_json
from .config import Config
from .evidence import source_context
from .local_smoke import object_schema
from .model_cache import ModelCache,ROOT,SemanticEncoder
from .public_history_packing_trial import history_scores
from .public_usage_replay import fixtures
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


ARMS = ('global','related_history','random_history')
MAX_EXTRA = 10
PANEL_TOKENS = 2700
CONTROL_SEED = 2026120157
PROMPT = (
    'Select evidence excerpts that jointly answer the question. Give the source IDs in priority order, '
    'up to 24. Match the people, time and relations in the question. Include excerpts needed for separate '
    'parts or to connect facts. Use only the shown IDs. Output JSON with source_ids.'
)


def trim_context(ids, raw, cfg, budget):
    kept = []
    context = ''
    for sid in ids:
        if sid in kept or len(kept)>=cfg.max_selected_nodes:
            continue
        text, _ = source_context([dict(source_ids=kept+[sid])],raw)
        if len(text.encode('utf-8'))<=cfg.budget_bytes and count_tokens(text,cfg.tokenizer_sha256)<=budget:
            kept.append(sid)
            context = text
    return context,kept


def ordered_sources(notes, mids):
    return list(dict.fromkeys(sid for mid in mids for sid in notes[mid]['source_ids']))


def prepare(folder, ns, previous, routing):
    snapshot = folder/'memory.sqlite'
    checksum = digest(snapshot)
    with Store(snapshot) as base, Store(':memory:') as store:
        base.conn.backup(store.conn)
        rid = ns+'__compact_paired'
        cfg = Config(**store.get_run(rid)['config'])
        if cfg.budget_tokens!=2000:
            raise ValueError('The frozen retrieval profile changed')
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        original = Retriever(store,encoder,cfg)
        notes = {n['memory_id']:n for n in store.list_nodes(ns)}
        raw = {r['interaction_id']:r for r in store.list_raw(ns)}
        wide_cfg = replace(cfg,direct_k=len(notes))
        wide_id = ns+'__panel_expansion_scores'
        store.create_run(wide_id,ns,'static',wide_cfg.to_dict())
        wide = Retriever(store,encoder,wide_cfg)
        history = {r['index']:r for r in previous['support']}
        vectors = {i:encoder.encode(item['question']) for i,item in history.items()}
        routes = {r['index']:r['routed_supports'] for r in routing['cases']}
        ready = []
        for row in previous['cases']:
            gold = set(row['gold'])
            if not gold or gold<=set(row['static']['sources']):
                continue
            i,q = row['index'],row['question']
            old = original.retrieve(rid,q)
            if old['source_ids']!=row['static']['sources']:
                raise ValueError('Original context changed')
            prior = ordered_sources(notes,old['selected_ids'])
            whole = wide.retrieve(wide_id,q)['ranked']
            available = ordered_sources(notes,[m['memory_id'] for m in whole])
            other = Random(f'{CONTROL_SEED}:{ns}:{i}').sample(sorted(history),len(routes[i]))
            expansion = {'global':available}
            for role,ids in [('related_history',routes[i]),('random_history',other)]:
                weights = history_scores(encoder,vectors,history,ids,q)
                expansion[role] = ordered_sources(notes,sorted(weights,key=lambda m:(-weights[m],m)))
            alternatives = {a:[s for s in x if s not in set(prior)] for a,x in expansion.items()}
            n = min(MAX_EXTRA,*(len(v) for v in alternatives.values()))
            # All panels keep the complete original context and the same number of added sources.
            while True:
                panels = {a:source_context([dict(source_ids=prior+extras[:n])],raw)
                          for a,extras in alternatives.items()}
                if all(count_tokens(t,cfg.tokenizer_sha256)<=PANEL_TOKENS for t,_ in panels.values()):
                    break
                if not n:
                    raise ValueError('The original context does not fit the selector panel')
                n-=1
            ready.append(dict(index=i,question=q,gold=sorted(gold),original=old['source_ids'],original_order=prior,
                              extra=n,panels=panels,unrelated_request_ids=other))
    if digest(snapshot)!=checksum or any(not x['cached'] for x in cache.log):
        raise ValueError('Panel preparation altered a snapshot or requested inference')
    return cfg,raw,ready


def measure(rows):
    baseline = 100*mean(len(set(r['gold'])&set(r['original']))/len(r['gold']) for r in rows)
    arms = {}
    for arm in ARMS:
        measurements = [r['arms'][arm] for r in rows]
        arms[arm]=dict(recall=100*mean(r['recall'] for r in measurements),
                       available_recall=100*mean(r['available_recall'] for r in measurements),
                       changes=sum(r['arms'][arm]['selected']!=r['original'] for r in rows),
                       mean_selector_tokens=mean(r['selector_tokens'] for r in measurements))
    return dict(questions=len(rows),original_recall=baseline,arms=arms)


def experiment(root,out,prepare_only=False):
    feedback = root/'public_verified_feedback/recall.json'
    routing_artifact = root/'public_history_routing/coverage.json'
    source = read_json(feedback)
    routing = read_json(routing_artifact)
    if routing['protocol']['prior_sha256']!=digest(feedback):
        raise ValueError('The frozen support requests differ')
    prepared = {}
    models = []
    for folder,p,_,_,_ in fixtures(root):
        ns = p['namespace']
        if digest(folder/'memory.sqlite')!=source['protocol']['inputs'][ns]['snapshot_sha256']:
            raise ValueError('The dialogue snapshot changed')
        prepared[ns] = prepare(folder,ns,source['dialogues'][ns],routing['dialogues'][ns])
        models.append(read_json(folder/'inference.json')['digests'])
    plan = dict(code_sha256=digest(Path(__file__)),previous_sha256=[digest(feedback),digest(routing_artifact)],
                panel_tokens=PANEL_TOKENS,budget=2000,arms=list(ARMS),max_extra=MAX_EXTRA,control_seed=CONTROL_SEED,
                queries={ns:[r['index'] for r in rows] for ns,(_,_,rows) in prepared.items()},
                hypothesis='Related historical queries offer useful evidence beyond equally many global or '
                           'random-history sources when a local reader selects the final evidence.',
                primary='Annotated source recall with the same local selector and exact context budget.',
                scope='All previously inspected evaluation questions missing marked evidence. The selection '
                      'model receives only the question and candidate passages. No test annotations in its prompt.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The history-selector protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    print({ns:len(rows) for ns,(_,_,rows) in prepared.items()},flush=True)
    if prepare_only:
        return
    cache = ModelCache(max_calls=sum(len(rows) for _,_,rows in prepared.values())*len(ARMS))
    if any(m!=cache.digests for m in models):
        raise ValueError('The local models differ from the completed benchmarks')
    result = {}
    for ns,(cfg,raw,rows) in prepared.items():
        for row in rows:
            gold = set(row['gold'])
            row['arms'] = {}
            for arm,(ui,ids) in row['panels'].items():
                schema = object_schema({'source_ids':{'type':'array','maxItems':24,'items':{'type':'string','enum':ids}}})
                reply = cache.chat([dict(role='system',content=PROMPT),
                                    dict(role='user',content=ui+'\nQuestion: '+row['question'])],
                                   schema,'history_panel_selector',512)
                ordered = json.loads(reply['message']['content'])['source_ids']
                if (not isinstance(ordered,list) or not all(isinstance(s,str) for s in ordered)
                        or not set(ordered)<=set(ids)):
                    raise ValueError('The selector returned an unavailable source')
                _,packed = trim_context(ordered+row['original_order'],raw,cfg,cfg.budget_tokens)
                row['arms'][arm]=dict(recall=len(gold&set(packed))/len(gold),available_recall=len(gold&set(ids))/len(gold),
                                     selected=sorted(packed,key=lambda s:(raw[s]['source_order'],s)),offered_sources=ids,
                                     selector_tokens=reply['prompt_eval_count']+reply['eval_count'],
                                     receipt=cache.log[-1]['key'])
            del row['panels']
            print(ns,f'q{row["index"]:04}: all three panels',flush=True)
        summary=measure(rows)
        result[ns]=dict(summary=summary,cases=rows)
        print(ns,summary,flush=True)
    write_json(out/'recall.json',dict(protocol=plan,results=result,calls=cache.log,cloud_calls=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    experiment(args.runs,args.output,args.prepare_only)
