"""Separate adding missing evidence from removing existing passages."""
import argparse
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from .budget import count_tokens, tokenizer_fingerprint
from .cli import read_json, write_json
from .config import Config
from .evidence import source_context
from .model_cache import ModelCache, ROOT, SemanticEncoder
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer
from .retrieval import Retriever
from .seeded_budget_trial import SEEDS, check_reply, payload
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


ARMS = ('original','retained_only','retained_plus_annotation')
ORDER_SEED = 2026120134
SAMPLES = (('official_pilot_40','labeled_evidence_reader_conv26'),
           ('official_replication_49','labeled_evidence_reader_conv49'))


def fits(context, ids, cfg):
    return (len(ids)<=cfg.max_selected_nodes and len(context.encode('utf-8'))<=cfg.budget_bytes
            and count_tokens(context,cfg.tokenizer_sha256)<=cfg.budget_tokens)


def context_for(ids, raw):
    return source_context([dict(source_ids=ids)],raw)


def prepare(run, oracle):
    p = read_json(run/'protocol.json')
    scores = read_json(run/'scores.json')
    diagnostic = read_json(oracle/'scores.json')
    if digest(SOURCE)!=p['source_sha256'] or scores['protocol']!=p or scores['verified_answers']!=120:
        raise ValueError('The underlying public comparison changed')
    qa = read_json(SOURCE)[p['sample_index']]['qa']
    ns = p['namespace']
    snapshot = run/'memory.sqlite'
    hash0 = digest(snapshot)
    data = []
    with Store(snapshot) as store:
        rid = ns+'__compact_paired'
        cfg = Config(**store.get_run(rid)['config'])
        if cfg.budget_tokens!=2000:
            raise ValueError('Expected the 2000-token baseline')
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        engine = Retriever(store,SemanticEncoder(cache),cfg)
        notes = {n['memory_id']:n['source_ids'] for n in store.list_nodes(ns)}
        raw = {r['interaction_id']:r for r in store.list_raw(ns)}
        for r in diagnostic['cases']:
            if r['original_full_evidence']:
                continue
            index,q = r['index'],r['question']
            if (qa[index]['question']!=q or set(r['annotated_ids'])!=set(qa[index]['evidence'])
                    or not set(r['annotated_ids'])<=set(raw)):
                raise ValueError('The earlier annotation diagnosis changed')
            baseline = engine.retrieve(rid,q)
            saved = read_json(run/f'q{index:04}.json')['ours']
            if baseline['context']!=saved['context'] or baseline['source_ids']!=r['retrieved_ids']:
                raise ValueError('The scored original context did not reproduce')
            goal = set(r['annotated_ids'])
            missing = goal-set(baseline['source_ids'])
            if not missing:
                raise ValueError('The sample should have missing evidence')
            kept = list(r['annotated_ids'])
            if not fits(*context_for(kept,raw),cfg):
                raise ValueError('All annotated evidence cannot fit the cap')
            for mid in baseline['selected_ids']:
                for sid in notes[mid]:
                    if sid not in kept and fits(*context_for(kept+[sid],raw),cfg):
                        kept.append(sid)
            common = [s for s in kept if s not in missing]
            inherited = dict(original=(baseline['context'],baseline['source_ids']),retained_only=context_for(common,raw),
                             retained_plus_annotation=context_for(kept,raw))
            data.append(dict(index=index,question=q,arms=inherited,added=sorted(missing),
                             evicted=sorted(set(baseline['source_ids'])-set(kept))))
    if digest(snapshot)!=hash0 or any(not r['cached'] for r in cache.log):
        raise ValueError('The input snapshot changed or preparation requested inference')
    return p,qa,data


def measure(rows, indices, contrast):
    name,control = contrast
    deltas = [mean(r['arms'][name]['f1']-r['arms'][control]['f1'] for r in rows if r['index']==i)
              for i in indices]
    means = np.random.default_rng(42).choice(deltas,(10000,len(deltas)),replace=True).mean(axis=1)
    return dict(delta_points=100*mean(deltas),wins=sum(x>0 for x in deltas),losses=sum(x<0 for x in deltas),
                question_interval=[100*float(v) for v in np.quantile(means,[.025,.975])])


def experiment(root, out, prepare_only=False):
    prepared = [prepare(root/run,root/diag) for run,diag in SAMPLES]
    if sum(len(s[2]) for s in prepared)!=20 or any(len({q['index'] for q in s[2]})!=len(s[2]) for s in prepared):
        raise ValueError('The complete 20-question sample did not reproduce')
    plan = dict(code_sha256=digest(Path(__file__)),seeds=list(SEEDS),order_seed=ORDER_SEED,arms=list(ARMS),
                samples={p['namespace']:dict(questions=[r['index'] for r in q],benchmark_sha256=digest(root/run/'protocol.json'),
                            diagnosis_sha256=digest(root/diag/'scores.json'))
                         for (run,diag),(p,_,q) in zip(SAMPLES,prepared)},
                hypothesis='Inserting the missed annotated evidence helps when earlier relevant passages are retained.',
                primary='Paired F1 for retained-plus-annotation versus exactly the retained passages alone.',
                scope='Oracle diagnostic on all 20 previously observed questions that missed at least one annotated source. '
                      'Reference labels select added passages but are omitted from the reader prompt. '
                      'The removal-only control shares all retained passages and requires fewer input tokens.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The insertion protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    if prepare_only:
        print('Registered deterministic contexts for',[(p['namespace'],len(questions)) for p,_,questions in prepared],
              flush=True)
        return
    model = ModelCache(max_calls=sum(len(s[2]) for s in prepared)*len(SEEDS)*len(ARMS),context_length=16384)
    for run,_ in SAMPLES:
        if model.digests!=read_json(root/run/'inference.json')['digests']:
            raise ValueError('The local model differs from the recorded comparison')
    rng = Random(ORDER_SEED)
    answer_class,scorer = author_scorer()
    summaries = {}
    local_fingerprint = tokenizer_fingerprint()
    for p,qa,retrieved in prepared:
        fingerprint = p.get('our_configuration',{}).get('tokenizer_sha256',local_fingerprint)
        observations = []
        for item in retrieved:
            index,q = item['index'],item['question']
            for seed in SEEDS:
                order = list(ARMS)
                rng.shuffle(order)
                values = {}
                for arm in order:
                    ctx,ids = item['arms'][arm]
                    request = payload(model,ctx,q,ids,p['answer_temperature'],2048,seed,fingerprint)
                    key = dict(backend='ollama_seeded_chat',request=request,model_digest=model.digests[model.client.model])
                    result = model.request('annotated_insert_reader',key,lambda:model.client._request('/api/chat',request))
                    answer = check_reply(model,result,ids)
                    values[arm] = dict(answer=answer['answer'],citations=answer['source_ids'],
                                       receipt=model.log[-1]['key'],input_tokens=result['prompt_eval_count'])
                observations.append(dict(index=index,seed=seed,question=q,added=item['added'],
                                         evicted=item['evicted'],arms=values))
            print(p['namespace'],f'q{index:04}',flush=True)
        for row in observations:
            q = qa[row['index']]
            label = answer_class(question=q['question'],answer=q['answer'],category=q['category'],evidence=q['evidence'])
            for value in row['arms'].values():
                value['f1'] = scorer(value['answer'],label,False)[1]['f1']
        indices = [r['index'] for r in retrieved]
        stats = {arm:dict(f1=100*mean(r['arms'][arm]['f1'] for r in observations),
                          mean_input_tokens=mean(r['arms'][arm]['input_tokens'] for r in observations)) for arm in ARMS}
        contrasts = {f'{x}_vs_{y}':measure(observations,indices,(x,y)) for x,y in
                     [('retained_plus_annotation','retained_only'),('retained_plus_annotation','original'),
                      ('retained_only','original')]}
        summaries[p['namespace']]=dict(questions=len(indices),summary=stats,paired=contrasts,cases=observations)
        print(p['namespace'],stats,contrasts,flush=True)
    write_json(out/'scores.json',dict(protocol=plan,results=summaries,calls=model.log,cloud_calls=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    experiment(args.runs,args.output,args.prepare_only)
