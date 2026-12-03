"""Test the development-selected retrieval rules on unused questions."""
import argparse
from pathlib import Path
from random import Random
import re
from statistics import mean
from unittest.mock import patch

import numpy as np

from . import retrieval
from .budget import count_tokens
from .cli import read_json, write_json
from .config import Config
from .hybrid_fusion_trial import build_fusion
from .local_model import LocalModel
from .model_cache import EMBED_MODEL, ROOT, SemanticEncoder
from .official_pilot import SOURCE
from .store import Store
from .usage_data import digest
from .usage_diversity_trial import pack
from .usage_gate_replay import OfflineEmbeddingCache


SEED = 2026112249
SAMPLE_SIZE = 32
ARMS = ('baseline','diversity','fusion','combined')
FUSION = ROOT/'runs/hybrid_fusion_trial/recall.json'
RERANK = ROOT/'runs/evidence_rerank_trial/recall.json'


def normalize(question):
    return ' '.join(re.findall(r'\w+',question.casefold()))


def select_questions(qa, prior):
    rng = Random(SEED)
    seen = {normalize(qa[i]['question']) for i in prior}
    eligible = {c:[] for c in (1,2,3,4)}
    for i,question in enumerate(qa):
        normalized = normalize(question['question'])
        category = question['category']
        if category in eligible and normalized not in seen:
            eligible[category].append(i)
            seen.add(normalized)
    quotas = {c:min(len(indices),8) for c,indices in eligible.items()}
    while sum(quotas.values())<SAMPLE_SIZE:
        available = [c for c in quotas if quotas[c]<len(eligible[c])]
        if not available:
            raise ValueError('Not enough unique unused public questions')
        smallest = min(available,key=lambda c:(quotas[c],c))
        quotas[smallest]+=1
    return sorted(i for c, indices in eligible.items() for i in rng.sample(indices,quotas[c]))


def register(run, output):
    public = read_json(run/'protocol.json')
    sample = read_json(SOURCE)[public['sample_index']]
    if digest(SOURCE)!=public['source_sha256'] or sample['sample_id']!=public['namespace']:
        raise ValueError('Dataset changed from the public comparison')
    foundation = read_json(run/'our_build.json')
    fusion = read_json(FUSION)
    rerank = read_json(RERANK)
    selected_rule = rerank['selected']['diversity']
    plan = dict(namespace=sample['sample_id'],source_sha256=public['source_sha256'],
                public_protocol_sha256=digest(run/'protocol.json'),snapshot_sha256=foundation['snapshot_sha256'],
                coefficient_source={'fusion':digest(FUSION),'rerank':digest(RERANK)},
                embedding_digest=public['our_configuration']['embedding_digest'],
                code_sha256=digest(Path(__file__)),seed=SEED,
                questions=select_questions(sample['qa'],public['questions']),
                excluded=public['questions'],budget=2000,arms=list(ARMS),
                weights=fusion['protocol']['profiles'][fusion['selected_profile']],
                diversity=0.0 if selected_rule=='baseline' else float(selected_rule.removeprefix('diversity_')),
                query_scope='Unused questions in the same frozen conversation, excluding normalized exact duplicates. '
                            'Rule parameters were selected on conv-30.',
                primary='Mean annotated source recall under the exact 2000-token cap.')
    output.mkdir(parents=True,exist_ok=True)
    protocol = output/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The fresh-question protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    return plan, sample['qa']


def warm(plan, qa, endpoint, run, output):
    """Warm only the new query vectors in a CPU-only local helper."""
    cache = OfflineEmbeddingCache(plan['embedding_digest'])
    cache.client = LocalModel(endpoint,timeout=60)
    versions = {m['name']:m['digest'] for m in cache.client.models()['models']}
    if versions.get(EMBED_MODEL)!=plan['embedding_digest']:
        raise ValueError('Helper model differs from the frozen embedding model')
    witness = qa[plan['excluded'][0]]['question']
    old = SemanticEncoder(cache).encode(witness)
    prompt = 'Instruct: Given a question, retrieve passages that contain evidence to answer it.\nQuery: '+witness
    reply = cache.client._request('/api/embed',{'model':EMBED_MODEL,'input':[prompt],'truncate':False,
                                  'keep_alive':'2m','options':{'num_ctx':4096,'num_gpu':0}})
    new = np.asarray(reply['embeddings'][0],dtype=float)
    length = np.linalg.norm(new)
    if reply['model']!=EMBED_MODEL or new.shape!=old.shape or not np.isfinite(length) or not length:
        raise ValueError('Invalid parity vector')
    new /= length
    if not np.allclose(old,new,atol=1e-5,rtol=1e-5):
        raise ValueError('The helper does not reproduce the previous embedding runtime')
    cache.max_calls = len(plan['questions'])
    encoder = SemanticEncoder(cache)
    for i in plan['questions']:
        encoder.encode(qa[i]['question'])
    residency = cache.client._request('/api/ps')['models']
    if any(m.get('size_vram',0)>0 for m in residency):
        raise ValueError('The embedding helper used GPU memory')
    write_json(output/'embedding_receipts.json',dict(protocol_sha256=digest(output/'protocol.json'),
               benchmark_sha256=digest(run/'protocol.json'),max_witness_error=float(np.max(np.abs(old-new))),
               requests=cache.log,parity_requests=1,gpu_bytes=0))
    print('Cached new question vectors:',sum(not r['cached'] for r in cache.log),flush=True)


def evaluate(plan, qa, run, output):
    snapshot = run/'our_build.sqlite'
    if digest(snapshot)!=plan['snapshot_sha256']:
        raise ValueError('The frozen snapshot was modified')
    cache = OfflineEmbeddingCache(plan['embedding_digest'])
    encoder = SemanticEncoder(cache)
    rows = []
    ns = plan['namespace']
    with Store(snapshot) as source, Store(':memory:') as trial:
        source.conn.backup(trial.conn)
        config = Config(**trial.get_run(ns+'__compact_paired')['config'])
        if config.budget_tokens!=plan['budget'] or config.evidence_layout!='compact':
            raise ValueError('The retrieval budget or layout changed')
        rid = ns+'__fresh_questions'
        trial.create_run(rid,ns,'vector',config.to_dict())
        engine = retrieval.Retriever(trial,encoder,config)
        notes = {n['memory_id']:n for n in trial.list_nodes(ns)}
        raw = {s['interaction_id']:s for s in trial.list_raw(ns)}
        mids = sorted(notes)
        vectors = encoder.encode_many([notes[mid]['content'] for mid in mids])
        cosine = vectors @ vectors.T
        positions = {mid:i for i,mid in enumerate(mids)}
        state = trial.state_hash(ns,rid)
        for i in plan['questions']:
            question = qa[i]['question']
            base = engine.retrieve(rid,question)
            with patch.object(retrieval,'hybrid_scores',build_fusion(*plan['weights'])):
                fusion = engine.retrieve(rid,question)
            candidates = set(base['candidate_ids'])|set(fusion['candidate_ids'])
            distances = {(a,b):max(0.0,float(cosine[positions[a],positions[b]]))
                         for a in candidates for b in candidates}
            actual = {}
            for arm,result,penalty in [('baseline',base,0),('diversity',base,plan['diversity']),
                                       ('fusion',fusion,0),('combined',fusion,plan['diversity'])]:
                ids,text,source_ids = pack(result['ranked'],notes,raw,distances,config,penalty)
                if not penalty and (ids,text,source_ids)!=(result['selected_ids'],result['context'],result['source_ids']):
                    raise ValueError('Unadjusted packing changed the ranked output')
                tokens = count_tokens(text,config.tokenizer_sha256)
                if tokens>plan['budget']:
                    raise ValueError('A method exceeded the budget')
                actual[arm] = dict(sources=source_ids,tokens=tokens)
            rows.append(dict(index=i,question=question,**actual))
        if trial.state_hash(ns,rid)!=state:
            raise ValueError('The query changed frozen state')
    for row in rows:
        q = qa[row['index']]
        gold = set(q.get('evidence') or [])
        row['category'] = q['category']
        row['labeled_sources'] = sorted(gold) if gold<=set(raw) else []
        if row['labeled_sources']:
            for arm in ARMS:
                cited = set(row[arm]['sources'])
                row[arm].update(recall=len(cited&gold)/len(gold),complete=gold<=cited)
    labeled = [r for r in rows if r['labeled_sources']]
    summary = {}
    for arm in ARMS:
        deltas = [r[arm]['recall']-r['baseline']['recall'] for r in labeled]
        summary[arm] = dict(recall=100*mean(r[arm]['recall'] for r in labeled),
                            complete=100*mean(r[arm]['complete'] for r in labeled),
                            wins=sum(v>0 for v in deltas),losses=sum(v<0 for v in deltas),
                            mean_tokens=mean(r[arm]['tokens'] for r in rows))
    if digest(snapshot)!=plan['snapshot_sha256'] or any(not v['cached'] for v in cache.log):
        raise ValueError('Offline evaluation mutated input or made a model call')
    write_json(output/'recall.json',dict(protocol=plan,annotated=len(labeled),summary=summary,cases=rows))
    print(ns,len(labeled),summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','warm','evaluate'))
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_replication_49')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--embedding-url',default='http://127.0.0.1:11435')
    args = parser.parse_args()
    plan, questions = register(args.run,args.output)
    if args.stage=='warm':
        warm(plan,questions,args.embedding_url,args.run,args.output)
    elif args.stage=='evaluate':
        evaluate(plan,questions,args.run,args.output)
    else:
        print(plan['namespace'],len(plan['questions']),'questions fixed',flush=True)
