"""Only history logs and public question prompts enter the index builder."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime
import json, re, sys, tarfile, random
from scripts.friends_bench import prepare as prior
import pyarrow as pa

ROOT=prior.ROOT
OUT=ROOT/'runs/contextual-usage-20261214'
SRC=Path(__file__).resolve().parent
SHOWS=['friends','bigbang','theoffice']
METHODS=['embedder','bm25','a_mem','embedder_dialog','bm25_dialog']
digest=prior.digest
save=prior.save


def getrows(ns,split,columns):
    path=prior.source(f'dataset/DialSim-{ns}/{split}/data-00000-of-00001.arrow')
    return pa.ipc.open_stream(str(path)).read_all().select(columns).to_pylist()


def conditions(row,method):
    messages=json.loads(row['dialog_'+method])
    first=messages[0]['content']
    feedback=json.loads(row['implicit_feedback_'+method])
    if method.endswith('_dialog'):
        ids=[int(s) for s in re.findall(r'(?im)^\s*(?:Coversation|Conversation)\s*\[.*?Session #(\d+)\]',first)]
    else:
        ids=[f'D{a}:{b}' for a,b in re.findall(r'(?m)^[^\n]+?Session #(\d+) Turn (\d+)\r?$',first)]
    assert len(ids)==len(set(ids))==5 and feedback[0]['round']==1
    # Only the first logged interaction is used. No corrected response or reference.
    return dict(shown=ids,score=feedback[0]['satisfaction_score'],reply=messages[1]['content'])


def inputs(ns):
    cols=['test_idx','input_prompt']
    logs=[k+m for m in METHODS for k in ('dialog_','implicit_feedback_')]
    train=[dict(id=r['test_idx'],prompt=r['input_prompt'],logs={m:conditions(r,m) for m in METHODS})
           for r in getrows(ns,'train',cols+logs)]
    test=getrows(ns,'test',cols)
    assert len({r['id'] for r in train}|{r['test_idx'] for r in test})==len(train)+len(test)==300
    random.Random(42).shuffle(train)
    return train,test


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    docs={}
    for ns in SHOWS:
        tr,te=inputs(ns)
        save(OUT/(ns+'.train.json'),tr)
        save(OUT/(ns+'.test.json'),te)
        corpus=prior.source('corpus/DialSim-'+ns+'.txt')
        docs[ns+'.txt']=corpus
        docs[ns+'.train.json']=OUT/(ns+'.train.json')
        docs[ns+'.test.json']=OUT/(ns+'.test.json')
    for name in ('build_cache.py','common.py'):
        docs[name]=SRC/name
    docs['usage_bf16_build.py']=ROOT/'scripts/usage_bf16_build.py'
    docs['weights.sha256']=prior.OUT/'weights.sha256'
    save(OUT/'manifest.json',dict(dataset=prior.COMMIT,corpora=SHOWS,inputs={n:digest(p) for n,p in docs.items()},
         scope='Full split. No deletions. Train policy logs without labels. Test prompts only. Friends train '
               'for development. Friends test regression only. Bigbang and theoffice frozen evaluation.'))
    docs['manifest.json']=OUT/'manifest.json'
    with tarfile.open(OUT/'input.tar.xz','x:xz') as t:
        for n,p in docs.items():
            t.add(p,arcname=n)
    print((OUT/'input.tar.xz').stat().st_size,digest(OUT/'input.tar.xz'))


if __name__=='__main__':
    prepare()
