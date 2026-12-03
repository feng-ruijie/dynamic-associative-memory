"""Rebuild a screened graph through the original linker from verified cache entries."""
import argparse
import json
from pathlib import Path

from .cli import read_json, write_json
from .config import Config
from .content_link_screen_trial import candidates_for_screening
from .formation import link_memories
from .local_model import LocalModel
from .model_cache import ModelCache, ROOT, SemanticEncoder
from .retrieval import Retriever
from .store import Store
from .usage_data import digest


class CachedConstruction(ModelCache):
    def __init__(self, models):
        self.root = ROOT/'.local/model_cache'
        self.digests = models
        self.client = LocalModel(context_length=4096)
        self.max_calls = 0
        self.log = []


class ScreenedLinkRequests:
    def __init__(self, cache, keep):
        self.cache = cache
        self.keep = set(keep)
        self.decisions = []

    def chat(self, messages, schema, phase, max_output, *, temperature=0):
        if phase!='linking' or len(messages)!=2 or messages[1]['role']!='user':
            raise ValueError('This adapter supports the original link construction only')
        payload = json.loads(messages[1]['content'])
        mid = payload['new_memory']['memory_id']
        kept = mid in self.keep
        self.decisions.append(dict(memory_id=mid,kept=kept))
        if not kept:
            return {'message':{'content':'{"links":[]}'}}
        return self.cache.chat(messages,schema,phase,max_output,temperature=temperature)


def rebuild(run, screening_path, out):
    protocol = read_json(run/'protocol.json')
    source_metadata = read_json(run/'our_build.json')
    original_calls = read_json(run/'our_build_calls.json')
    screening = read_json(screening_path)
    original_snapshot = run/'our_build.sqlite'
    snapshot_hash = digest(original_snapshot)
    if (snapshot_hash!=source_metadata['snapshot_sha256']
            or source_metadata['models']!=protocol['models']
            or screening['protocol']['public_protocol_sha256']!=digest(run/'protocol.json')):
        raise ValueError('The frozen graph or screening report differs from the public benchmark')
    rule = screening['chosen']
    ns = protocol['namespace']
    config = Config(**protocol['our_configuration'])
    expected = [r for r in screening['cases'] if r['namespace']==ns]
    cache = CachedConstruction(protocol['models'])
    encoder = SemanticEncoder(cache)
    out.mkdir(parents=True,exist_ok=False)
    target = out/'screened.sqlite'
    with Store(original_snapshot) as source, Store(target) as rebuilt:
        raw = source.list_raw(ns)
        notes = source.list_nodes(ns)
        mids = [n['memory_id'] for n in notes]
        keep = candidates_for_screening(notes,encoder,ns)[rule]
        if keep!=screening['retained_notes'][ns][rule]:
            raise ValueError('The retained note set did not reproduce')
        for record in raw:
            rebuilt.add_raw(record)
        for note in notes:
            rebuilt.add_node(note)
        requests = ScreenedLinkRequests(cache,keep)
        counts = link_memories(rebuilt,requests,encoder,[ns])
        if [r['memory_id'] for r in requests.decisions]!=mids[1:]:
            raise ValueError('The original linker visited a different note order')
        original_edges = source.list_semantic_edges(ns)
        expected_edges = [e for e in original_edges if e['node_hi'] in requests.keep]
        if rebuilt.list_semantic_edges(ns)!=expected_edges:
            raise ValueError('The real screened linker produced different edges than the replay')
        if rebuilt.list_raw(ns)!=raw or rebuilt.list_nodes(ns)!=notes:
            raise ValueError('Graph screening changed the immutable source-bearing notes')
        rid = ns+'__compact_paired'
        rebuilt.create_run(rid,ns,'static',config.to_dict())
        frozen = rebuilt.state_hash(ns,rid)
        reader = Retriever(rebuilt,encoder,config)
        for row in expected:
            actual = reader.retrieve(rid,row['question'])
            if actual['context_hash']!=row[rule]['context_sha256']:
                raise ValueError(f'The rebuilt graph changed the replayed context for {row["id"]}')
        if rebuilt.state_hash(ns,rid)!=frozen or len(expected)!=32:
            raise ValueError('Evaluation changed the new graph or omitted registered questions')
    link_calls = [r for r in original_calls if r['kind']=='linking']
    if len(link_calls)!=len(mids)-1:
        raise ValueError('The original construction log is incomplete')
    retained = [r for mid,r in zip(mids[1:],link_calls) if mid in requests.keep]
    rebuilt_calls = [r for r in cache.log if r['kind']=='linking']
    if [r['key'] for r in rebuilt_calls]!=[r['key'] for r in retained] or any(not r['cached'] for r in cache.log):
        raise ValueError('The active link requests differ from the recorded construction responses')
    if digest(original_snapshot)!=snapshot_hash:
        raise ValueError('The original graph was modified')
    result = dict(namespace=ns,rule=rule,original_note_count=len(notes),original_edges=len(original_edges),
                  rebuilt_edges=counts[ns],original_link_requests=len(link_calls),
                  kept_link_requests=len(rebuilt_calls),skipped_link_requests=len(link_calls)-len(rebuilt_calls),
                  verified_contexts=len(expected),cold_build_link_prompt_tokens=sum(r['prompt_tokens'] for r in retained),
                  snapshot_sha256=digest(target),original_snapshot_sha256=snapshot_hash,screening_sha256=digest(screening_path),
                  construction_log_sha256=digest(run/'our_build_calls.json'),decisions=requests.decisions,
                  model_requests_in_replay=0)
    write_json(out/'verification.json',result)
    print({k:v for k,v in result.items() if k!='decisions'},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_replication_49')
    parser.add_argument('--screen',type=Path,default=ROOT/'runs/content_link_screen/recall.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    rebuild(args.run,args.screen,args.output)
