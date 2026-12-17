"""Environment checks only. No application memory or answer generation."""
from pathlib import Path
from time import perf_counter
import importlib.metadata
import hashlib,sys,os,subprocess,json


def paths():
    base=Path.cwd()
    upstream=base/'.local/baselines/lightmem-upstream'
    old=base/'runs/locomo-4b-official-20261212'
    sys.path[:0]=[str(base),str(old/'sources'),str(old),
                  str(base/'runs/scnet-live-lightmem-nonchange/deps'),
                  str(base/'runs/scnet-live-amem-nonchange/deps')]
    return base,upstream


def check(folder):
    start=perf_counter()
    base,source=paths()
    revision=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    assert revision=='80211869f55e9c2276a7e7f564356d6cb03b7d8c'
    print('git',revision,flush=True)
    versions={}
    for name in ('torch','transformers','sentence_transformers','llmlingua','qdrant-client','openai','tiktoken'):
        try:
            versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name]='missing'
    print(versions,flush=True)
    from types import SimpleNamespace,ModuleType
    import light_transport
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(base/'.local/scnet_models/Qwen3.5-4B',local_files_only=True)
    native,_,_=light_transport.setup(source,SimpleNamespace(tokenizer=tok),12,16000,False)
    os.chdir(folder)
    sys.path.insert(0,str(source/'experiments/locomo'))
    sys.modules.setdefault('spacy',ModuleType('spacy'))
    import add_locomo,search_locomo
    print('native ready',native.__file__,flush=True)
    payload=dict(revision=revision,versions=versions,seconds=perf_counter()-start,
        transport=hashlib.sha256(Path(light_transport.__file__).read_bytes()).hexdigest())
    with (folder/'probe.json').open('x') as out:
        json.dump(payload,out)


if __name__=='__main__':
    check(Path(sys.argv[1]).resolve())
