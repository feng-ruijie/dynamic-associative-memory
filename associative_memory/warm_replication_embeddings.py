"""Cache only the pinned vectors needed by an already registered comparison."""
import argparse
from pathlib import Path

from .cli import read_json, write_json
from .embedding import representation
from .model_cache import ModelCache, SemanticEncoder
from .official_pilot import SOURCE
from .store import Store
from .usage_data import digest


def warm(run):
    protocol = read_json(run/'protocol.json')
    snapshot = run/'our_build.sqlite'
    build = read_json(run/'our_build.json')
    if digest(SOURCE)!=protocol['source_sha256'] or digest(snapshot)!=build['snapshot_sha256']:
        raise ValueError('Registered benchmark or memory snapshot changed')
    cache = ModelCache(max_calls=3000,context_length=protocol['server_context'])
    expected_models = protocol.get('models', build['models'])
    if cache.digests != expected_models or cache.digests != build['models']:
        raise ValueError('Local models differ from the registered benchmark')
    encoder = SemanticEncoder(cache)
    ns = protocol['namespace']
    with Store(snapshot) as source:
        notes = source.list_nodes(ns)
        raw = {r['interaction_id']:r for r in source.list_raw(ns)}
    passage_vectors = [' '.join(raw[s]['content'] for s in note['source_ids']) for note in notes]
    encoder.encode_many([representation(n) for n in notes])
    encoder.encode_many(passage_vectors)
    sample = read_json(SOURCE)[protocol['sample_index']]
    if sample['sample_id']!=ns:
        raise ValueError('The frozen namespace differs from the original dataset')
    for i in protocol['questions']:
        encoder.encode(sample['qa'][i]['question'])
    if digest(snapshot)!=build['snapshot_sha256'] or any(r['kind']!='embedding' for r in cache.log):
        raise ValueError('Only the vector cache may change during preloading')
    misses = sum(not r['cached'] for r in cache.log)
    write_json(run/'embedding_preload.json',dict(protocol_sha256=digest(run/'protocol.json'),
              method_sha256=digest(Path(__file__)),models=cache.digests,notes=len(notes),
              calls=cache.log,new_local_embeddings=misses,cloud_calls=0))
    print(ns,'embeddings cached',len(cache.log), 'new',misses,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    warm(parser.parse_args().run)
