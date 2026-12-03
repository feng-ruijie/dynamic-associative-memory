"""Measure cached author keyword expansion as a semantic query channel."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from .archived_query_expansion_trial import RUNS, prepare
from .cli import read_json,write_json
from .config import Config
from .local_model import LocalModel
from .model_cache import EMBED_MODEL,ROOT,SemanticEncoder
from .public_history_packing_confirmation import PREFIX
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


ARMS = {'original':0.0,'blended':0.50,'expansion_only':1.0}


class QueryBlend:
    def __init__(self, encoder, expanded, fraction):
        self.encoder = encoder
        self.expanded = expanded
        self.fraction = fraction
        self.model_id = encoder.model_id

    def encode_many(self,texts):
        return self.encoder.encode_many(texts)

    def encode(self,question):
        original = self.encoder.encode(question)
        combined = (1-self.fraction)*original+self.fraction*self.expanded[question]
        length = np.linalg.norm(combined)
        if not length:
            raise ValueError('Blended query has zero norm')
        return combined/length


def freeze(root,out):
    groups = []
    pins = []
    for d in RUNS:
        folder = root/d
        public,rows = prepare(folder)
        groups.append((folder,public,rows))
        pins.append(read_json(folder/'inference.json')['digests'][EMBED_MODEL])
    if len(set(pins))!=1:
        raise ValueError('The public runs use different embedding models')
    plan = dict(code_sha256=digest(Path(__file__)),model_digest=pins[0],arms=ARMS,budget=2000,
                inputs={p['namespace']:dict(score_sha256=digest(f/'scores.json'),memory_sha256=digest(f/'memory.sqlite'),
                                queries=[r['qid'] for r in rows]) for f,p,rows in groups},
                hypothesis='Blending the same local embeddings of the question and archived keywords '
                           'improves annotated evidence recall without changing other retrieval channels.',
                primary='Blended versus original query recall in the same 2000-token evidence budget.',
                scope='Lexical scoring still sees the unmodified question. Extra keyword-generation tokens '
                      'are computed from stored receipts. Expansion vectors are newly encoded in one local batch.')
    out.mkdir(parents=True,exist_ok=True)
    path = out/'protocol.json'
    if path.exists() and read_json(path)!=plan:
        raise ValueError('The semantic expansion protocol changed')
    if not path.exists():
        write_json(path,plan)
    return groups,plan,digest(path)


def warm(groups, plan, fingerprint, out):
    path = out/'vectors.json'
    keywords = sorted({row['keywords'] for _,_,rows in groups for row in rows})
    if path.exists():
        old = read_json(path)
        if old['protocol_sha256']!=fingerprint or set(old['vectors'])!=set(keywords):
            raise ValueError('The stored vectors belong to a different query set')
        return
    previous = SemanticEncoder(OfflineEmbeddingCache(plan['model_digest']))
    witnesses = [r['question'] for _,_,rows in groups for r in rows[:2]]
    expected = [previous.encode(q) for q in witnesses]
    client = LocalModel('http://127.0.0.1:11434',timeout=120)
    versions = {m['name']:m['digest'] for m in client.models()['models']}
    if versions.get(EMBED_MODEL)!=plan['model_digest']:
        raise ValueError('The local embedding model does not match the earlier trials')
    encoded = client._request('/api/embed',dict(model=EMBED_MODEL,input=[PREFIX+t for t in witnesses+keywords],
                             truncate=False,keep_alive=0,options=dict(num_ctx=4096,num_gpu=0)))
    vectors = np.asarray(encoded['embeddings'],dtype=float)
    if encoded['model']!=EMBED_MODEL or vectors.shape!=(len(keywords)+len(witnesses),len(expected[0])):
        raise ValueError('Unexpected embedding batch shape or model')
    lengths = np.linalg.norm(vectors,axis=1)
    if not np.isfinite(vectors).all() or not (lengths>0).all():
        raise ValueError('Invalid query vector')
    vectors /= lengths[:,None]
    errors = []
    for old,new in zip(expected,vectors[:len(witnesses)]):
        if not np.allclose(old,new,atol=1e-5,rtol=1e-5):
            raise ValueError('Batch encoding differs from the recorded solo encoding')
        errors.append(float(np.max(np.abs(old-new))))
    write_json(path,dict(protocol_sha256=fingerprint,parity_witness_errors=errors,new_local_batches=1,
                        model_digest=plan['model_digest'],vectors={k:v.tolist() for k,v in zip(keywords,vectors[len(witnesses):])}))
    print('Encoded archived keyword strings:',len(keywords),'parity errors:',errors,flush=True)


def evaluate(folder, public, examples, vectors):
    ns = public['namespace']
    snapshot = folder/'memory.sqlite'
    checksum = digest(snapshot)
    results = []
    with Store(snapshot) as store:
        rid = ns+'__compact_paired'
        cfg = Config(**store.get_run(rid)['config'])
        if cfg.budget_tokens!=2000:
            raise ValueError('Original context budget changed')
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        query_vectors = {}
        variants = {'original':Retriever(store,encoder,cfg)}
        variants.update({name:Retriever(store,QueryBlend(encoder,query_vectors,value),cfg)
                         for name,value in ARMS.items() if name!='original'})
        notes = {n['memory_id']:n['source_ids'] for n in store.list_nodes(ns)}
        frozen = store.state_hash(ns,rid)
        for case in examples:
            query_vectors[case['question']] = np.asarray(vectors[case['keywords']],dtype=float)
            predicted = {arm:r.retrieve(rid,case['question']) for arm,r in variants.items()}
            if predicted['original']['context']!=case['original_context']:
                raise ValueError('The original public context did not reproduce')
            gold = set(case['gold'])
            arms = {}
            for arm,response in predicted.items():
                if response['context_tokens']>2000:
                    raise ValueError('Expanded query exceeded the budget')
                candidates = {sid for m in response['candidate_ids'] for sid in notes[m]}
                actual = set(response['source_ids'])
                arms[arm]=dict(sources=response['source_ids'],context_hash=response['context_hash'],
                               candidate_recall=len(candidates&gold)/len(gold) if gold else None,
                               recall=len(actual&gold)/len(gold) if gold else None,
                               complete=gold<=actual if gold else None)
            results.append(dict({k:v for k,v in case.items() if k!='original_context'},arms=arms))
        if store.state_hash(ns,rid)!=frozen or any(not x['cached'] for x in cache.log):
            raise ValueError('Semantic replay altered the frozen state or made a new request')
    if digest(snapshot)!=checksum:
        raise ValueError('The evaluation modified a frozen snapshot')
    labeled = [r for r in results if r['gold']]
    scores={arm:dict(recall=100*mean(r['arms'][arm]['recall'] for r in labeled),
                     candidate_recall=100*mean(r['arms'][arm]['candidate_recall'] for r in labeled),
                     complete=100*mean(r['arms'][arm]['complete'] for r in labeled),
                     changed_contexts=sum(r['arms'][arm]['context_hash']!=r['arms']['original']['context_hash']
                                          for r in results)) for arm in ARMS}
    return dict(annotated=len(labeled),questions=len(results),summary=scores,cases=results)


def experiment(root,out):
    split,plan,stamp = freeze(root,out)
    warm(split,plan,stamp,out)
    vectors = read_json(out/'vectors.json')['vectors']
    outputs = {}
    for folder,p,rows in split:
        item = evaluate(folder,p,rows,vectors)
        outputs[p['namespace']]=item
        print(p['namespace'],item['summary'],flush=True)
    write_json(out/'recall.json',dict(protocol=plan,queries_sha256=digest(out/'vectors.json'),dialogues=outputs,
                                     additional_generation_requests=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.runs,args.output)
