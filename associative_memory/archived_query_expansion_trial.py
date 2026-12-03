"""Isolate the lexical value and recorded cost of the author's query expansion."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean

from .cli import read_json,write_json
from .config import Config
from .embedding import representation
from .evidence import _bm25,_terms
from .excerpt_budget_trial import STOPWORDS
from .model_cache import ROOT,SemanticEncoder
from .public_history_packing_trial import pack
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


RUNS = ('official_pilot_40','official_replication_49')
EXTRA = 20
BOOST = 0.12
ARMS = ('static','question_extra','expanded_extra','question_boost','expanded_boost')


def words(value):
    return ' '.join(sorted(set(_terms(value))-STOPWORDS))


def prepare(run):
    public = read_json(run/'protocol.json')
    score = read_json(run/'scores.json')
    if score['verified_answers']!=120 or score['protocol']!=public:
        raise ValueError('The verified public comparison changed')
    cases = []
    for row in score['cases']:
        if row['category']==5:
            continue
        frozen = read_json(run/(row['qid']+'.json'))
        reference = frozen['author']
        receipt_path = ROOT/'.local/model_cache'/(reference['query_key']+'.json')
        receipt = read_json(receipt_path)
        recorded = json.loads(receipt['message']['content'])['keywords']
        if (receipt['model']!=public['generator'] or receipt['done_reason']!='stop'
                or recorded!=reference['expanded_query'] or row['question']!=frozen['question']):
            raise ValueError('The author-generated query keywords did not verify')
        cases.append(dict(qid=row['qid'],question=row['question'],original_context=frozen['ours']['context'],
                          gold=row['evidence'] if row['ours']['evidence_recall'] is not None else [],
                          keywords=recorded,expansion_receipt=reference['query_key'],
                          expansion_input_tokens=receipt['prompt_eval_count'],expansion_output_tokens=receipt['eval_count']))
    if len(cases)!=32:
        raise ValueError('The full answerable sample is required')
    return public,cases


def evaluate(run, public, cases):
    ns = public['namespace']
    path = run/'memory.sqlite'
    checksum = digest(path)
    results = []
    with Store(path) as source, Store(':memory:') as db:
        source.conn.backup(db.conn)
        rid = ns+'__compact_paired'
        cfg = Config(**db.get_run(rid)['config'])
        if cfg.budget_tokens!=2000:
            raise ValueError('Expected an unchanged 2000-token budget')
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        notes = {n['memory_id']:n for n in db.list_nodes(ns)}
        raw = {r['interaction_id']:r for r in db.list_raw(ns)}
        documents = {mid:representation(n) for mid,n in notes.items()}
        baseline = Retriever(db,encoder,cfg)
        wide_config = replace(cfg,direct_k=len(notes))
        wide_id = ns+'__expansion_scores'
        db.create_run(wide_id,ns,'static',wide_config.to_dict())
        wide = Retriever(db,encoder,wide_config)
        frozen = db.state_hash(ns,rid)
        for row in cases:
            q = row['question']
            base = baseline.retrieve(rid,q)
            if base['context']!=row['original_context']:
                raise ValueError('The archived comparison context did not reproduce')
            initial = {r['memory_id']:r['score'] for r in base['ranked']}
            all_scores = {r['memory_id']:r['score'] for r in wide.retrieve(wide_id,q)['ranked']}
            lexical = {name:_bm25(words(text),documents)
                       for name,text in [('question',q),('expanded',row['keywords'])]}
            ranks = {k:sorted((a for a in all_scores if scores[a]>0),key=lambda a:(-scores[a],-all_scores[a],a))
                     for k,scores in lexical.items()}
            outside = {k:[m for m in order if m not in initial] for k,order in ranks.items()}
            amount = min(EXTRA,*[len(items) for items in outside.values()])
            selections = {'static':(initial,base['source_ids'])}
            for k,mids in outside.items():
                pool = {**{m:all_scores[m] for m in mids[:amount]},**initial}
                bias = {m:15/(14+i) for i,m in enumerate(ranks[k],1)}
                reranked = {m:s+BOOST*bias.get(m,0.0) for m,s in pool.items()}
                selections[k+'_extra'] = pool,pack(pool,notes,raw,cfg)
                selections[k+'_boost'] = pool,pack(reranked,notes,raw,cfg)
            gold = set(row['gold'])
            arms = {}
            for name,(pool,ids) in selections.items():
                candidates = {s for n in pool for s in notes[n]['source_ids']}
                arms[name] = dict(sources=ids,candidate_recall=len(gold&candidates)/len(gold) if gold else None,
                                  recall=len(gold&set(ids))/len(gold) if gold else None,
                                  complete=gold<=set(ids) if gold else None)
            results.append(dict({k:v for k,v in row.items() if k!='original_context'},added_count=amount,arms=arms))
        if db.state_hash(ns,rid)!=frozen or any(not r['cached'] for r in cache.log):
            raise ValueError('Offline comparison changed state or requested a model')
    if digest(path)!=checksum:
        raise ValueError('Frozen memory changed')
    annotated = [r for r in results if r['gold']]
    stats = {arm:dict(candidate_recall=100*mean(r['arms'][arm]['candidate_recall'] for r in annotated),
                     recall=100*mean(r['arms'][arm]['recall'] for r in annotated),
                     complete=100*mean(r['arms'][arm]['complete'] for r in annotated)) for arm in ARMS}
    return dict(questions=len(results),annotated=len(annotated),arms=stats,
                mean_expansion_tokens=mean(r['expansion_input_tokens']+r['expansion_output_tokens'] for r in results),
                mean_extra=mean(r['added_count'] for r in results)),results


def experiment(root, out):
    prepared = [(root/d,*prepare(root/d)) for d in RUNS]
    plan = dict(method_sha256=digest(Path(__file__)),extra=EXTRA,boost=BOOST,budget=2000,arms=list(ARMS),
                sources={p['namespace']:dict(scores_sha256=digest(f/'scores.json'),
                                            memory_sha256=digest(f/'memory.sqlite'))
                         for f,p,_ in prepared},
                hypothesis='The cached author-generated search terms recall evidence the original question terms miss.',
                primary='Source recall under the same 2000-token cap and matched extra candidate count.',
                scope='Replay existing query-generation receipts. A deployed expanded arm would still '
                      'pay for one additional keyword-generation request per question.')
    out.mkdir(parents=True,exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed)!=plan:
        raise ValueError('The keyword-replay protocol changed')
    if not fixed.exists():
        write_json(fixed,plan)
    data = {}
    for folder,p,cases in prepared:
        stats,rows = evaluate(folder,p,cases)
        data[p['namespace']]=dict(summary=stats,cases=rows)
        print(p['namespace'],stats,flush=True)
    write_json(out/'recall.json',dict(protocol=plan,results=data,model_requests=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.runs,args.output)
