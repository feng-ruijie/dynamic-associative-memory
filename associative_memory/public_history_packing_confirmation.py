"""Run the locked history-packing comparison on unused conv-42 questions."""
import argparse
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import numpy as np

from . import public_history_packing_trial as pilot
from .cli import read_json, write_json
from .config import Config
from .fresh_question_trial import normalize
from .local_model import LocalModel
from .model_cache import EMBED_MODEL, ROOT, SemanticEncoder
from .official_pilot import SOURCE
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


PREFIX = 'Instruct: Given a question, retrieve passages that contain evidence to answer it.\nQuery: '
ROUTED = 3


class RegisteredEncoder(SemanticEncoder):
    """Read held-out vectors from the experiment and earlier vectors from the archive."""
    def __init__(self, cache, qa, vectors):
        super().__init__(cache)
        self.memory.update({PREFIX+qa[int(i)]['question']:np.asarray(v,dtype=float) for i,v in vectors.items()})


def configuration(run, out):
    registry = out/'registration.json'
    reg = read_json(registry)
    public = read_json(run/'protocol.json')
    snapshot = run/'our_build.sqlite'
    if (reg['source_sha256']!=digest(SOURCE) or reg['public_protocol_sha256']!=digest(run/'protocol.json')
            or reg['snapshot_sha256']!=digest(snapshot) or reg['namespace']!=public['namespace']
            or reg['method_sha256']!=digest(Path(pilot.__file__))
            or reg['pilot_sha256']!=digest(ROOT/'runs/public_history_packing/recall.json')):
        raise ValueError('The registered history-packing experiment inputs changed')
    sample = read_json(SOURCE)[public['sample_index']]
    qa = sample['qa']
    support = [i for i in public['questions'] if qa[i]['category']!=5]
    new = reg['selection']
    if (sample['sample_id']!=reg['namespace'] or support!=reg['support'] or len(new)!=32
            or len(set(new))!=32 or set(new)&set(public['questions'])
            or {normalize(qa[i]['question']) for i in new}&{normalize(qa[i]['question']) for i in public['questions']}):
        raise ValueError('The unused-question partition changed or overlaps the earlier questions')
    return reg,public,qa,snapshot,digest(registry)


def warm(run, out, endpoint):
    reg,public,qa,_,fingerprint = configuration(run,out)
    output = out/'query_vectors.json'
    if output.exists():
        data = read_json(output)
        if data['registration_sha256']!=fingerprint or set(map(int,data['vectors']))!=set(reg['selection']):
            raise ValueError('Existing vectors belong to a different registration')
        return
    model = LocalModel(endpoint,timeout=120)
    versions = {m['name']:m['digest'] for m in model.models()['models']}
    pinned = public['our_configuration']['embedding_digest']
    if versions.get(EMBED_MODEL)!=pinned:
        raise ValueError('The local embedding model has changed')
    witnesses = [next(i for i in reg['support'] if qa[i]['category']==category) for category in (1,2,3,4)]
    prior = SemanticEncoder(OfflineEmbeddingCache(pinned))
    expected = [prior.encode(qa[i]['question']) for i in witnesses]
    ids = witnesses + reg['selection']
    prompts = [PREFIX+qa[i]['question'] for i in ids]
    response = model._request('/api/embed',{'model':EMBED_MODEL,'input':prompts,'truncate':False,'keep_alive':0,
                                           'options':{'num_ctx':4096,'num_gpu':0}})
    vectors = np.asarray(response['embeddings'],dtype=float)
    if response['model']!=EMBED_MODEL or vectors.shape!=(len(ids),len(expected[0])) or not np.isfinite(vectors).all():
        raise ValueError('The local server returned invalid batch vectors')
    lengths = np.linalg.norm(vectors,axis=1)
    if not (lengths>0).all():
        raise ValueError('The local server returned an empty query vector')
    vectors /= lengths[:,None]
    differences = []
    for i,(old,new) in enumerate(zip(expected,vectors[:len(expected)])):
        if not np.allclose(old,new,atol=1e-5,rtol=1e-5):
            raise ValueError('Batch encoding disagrees with the archived single-request encoding')
        differences.append(dict(witness=witnesses[i],max_absolute_difference=float(np.max(np.abs(old-new)))))
    write_json(output,dict(registration_sha256=fingerprint,model_digest=pinned,parity_witnesses=differences,
                           vectors={str(i):v.tolist() for i,v in zip(reg['selection'],vectors[len(witnesses):])},
                           embedding_batches=1,query_count=len(reg['selection']),cloud_calls=0))
    print('Local query batch validated:',len(reg['selection']),differences,flush=True)


def evaluate(run, out):
    reg,public,qa,snapshot,fingerprint = configuration(run,out)
    data = read_json(out/'query_vectors.json')
    cfg = Config(**public['our_configuration'])
    if (data['registration_sha256']!=fingerprint or data['model_digest']!=cfg.embedding_digest
            or set(map(int,data['vectors']))!=set(reg['selection']) or cfg.budget_tokens!=reg['budget']):
        raise ValueError('The vectors differ from the locked experiment')
    cache = OfflineEmbeddingCache(cfg.embedding_digest)
    encoder = RegisteredEncoder(cache,qa,data['vectors'])
    ns = reg['namespace']
    rid = ns+'__compact_paired'
    support = []
    cases = []
    routing = []
    with Store(snapshot) as source:
        prior = Retriever(source,encoder,cfg)
        known_sources = {r['interaction_id'] for r in source.list_raw(ns)}
        h = reg['support']
        matrix = np.stack([encoder.encode(qa[i]['question']) for i in h])
        before = source.state_hash(ns,rid)
        for i in h:
            question = qa[i]['question']
            selected = prior.retrieve(rid,question)['selected_ids']
            support.append(dict(index=i,question=question,shown=selected))
        for i in reg['selection']:
            q = qa[i]['question']
            static = prior.retrieve(rid,q)
            similarity = matrix @ encoder.encode(q)
            ordered = sorted(range(len(h)),key=lambda j:(-float(similarity[j]),h[j]))
            routing.append(dict(index=i,routed_supports=[h[j] for j in ordered[:ROUTED]]))
            cases.append(dict(index=i,question=q,static=dict(sources=static['source_ids'])))
        if source.state_hash(ns,rid)!=before:
            raise ValueError('The frozen graph changed')
    # Reference sources are used for the held-out evidence score.
    for r in cases:
        gold = set(qa[r['index']].get('evidence') or [])
        r['gold'] = sorted(gold) if gold<=known_sources else []
    local = out/'memory.sqlite'
    if not local.exists():
        tmp = local.with_suffix('.tmp')
        copyfile(snapshot,tmp)
        tmp.replace(local)
    if digest(local)!=reg['snapshot_sha256']:
        raise ValueError('The working copy differs from the registered graph')
    with patch.object(pilot,'BOOSTS',(reg['boost'],)), patch.object(
            pilot,'SemanticEncoder',lambda read_cache:RegisteredEncoder(read_cache,qa,data['vectors'])):
        rows = pilot.run_dialogue(out,ns,dict(support=support,cases=cases),dict(cases=routing))
        result = pilot.summary(rows)
    if digest(snapshot)!=reg['snapshot_sha256'] or any(not r['cached'] for r in cache.log):
        raise ValueError('The evaluation altered a frozen input or requested inference')
    selected = str(reg['boost'])
    change = result['nearest'][selected]['recall']-result['static']
    output = dict(registration_sha256=fingerprint,vectors_sha256=digest(out/'query_vectors.json'),
                  method_sha256=digest(Path(__file__)),summary=result,primary_delta_points=change,
                  question_count=len(cases),annotated=len(rows),rows=rows,model_requests_in_replay=0)
    write_json(out/'recall.json',output)
    print(reg['namespace'],len(rows),result,'nearest change',change,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('warm','evaluate'))
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_replication_42')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/public_history_packing_conv42')
    parser.add_argument('--embedding-url',default='http://127.0.0.1:11434')
    args = parser.parse_args()
    if args.stage=='warm':
        warm(args.run,args.output,args.embedding_url)
    else:
        evaluate(args.run,args.output)
