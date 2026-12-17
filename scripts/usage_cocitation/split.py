"""Seal LoCoMo evaluation IDs. The support queue contains only IDs and question text."""
from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter
import unicodedata

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/locomo-deepseek-96-20261212'
SOURCE=ROOT/'data/locomo/locomo10.json'
SEED='usage-citation-20261213-01'
N_SUPPORT=40
N_DEV=12
MAX_COS=.85
MAX_LEX=.60
MAX_SEQUENCE=.82


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open('x',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def norm(q):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',q).casefold()))


def pair(a,b):
    words=set(a.split())
    other=set(b.split())
    return len(words & other)/len(words | other),SequenceMatcher(None,a,b,autojunk=False).ratio()


def split(out):
    import usage_bf16_build as backend
    from associative_memory.model_cache import SemanticEncoder
    started=perf_counter()
    protocol=read(BASE/'protocol.json')
    if (digest(BASE/'protocol.json')!='3f051af5214e8e64ba1c92d0d74594072deb47bd7f34189a41857159bb7b2c14'
            or digest(SOURCE)!=protocol['source_sha256'] or digest(BASE/'cohort.json')!=protocol['original_cohort_sha256']):
        raise ValueError('Original cohort changed')
    old=read(BASE/'cohort.json')['cohorts']
    groups=protocol['cohort']
    test,allowed=[],[]
    data=read(SOURCE)
    for ns,g in groups.items():
        sample=data[g['profile']]
        assert sample['sample_id']==ns and set(g['indices'])<=set(old[ns]['indices'])
        for i,item in enumerate(sample['qa']):
            row=dict(ns=ns,index=i,question=item['question'])
            if i in g['indices']:
                test.append(row)
            elif i not in old[ns]['indices'] and item['category'] in (1,2,3,4):
                allowed.append(row)
    assert len(test)==96
    del data
    class Stub:
        def embed(self, items):
            return np.zeros((len(items),1))
    enc=SemanticEncoder(Stub())
    def key(q):
        enc.memory.clear()
        enc.encode(q)
        return next(iter(enc.memory))
    hashes=[x.split()[0] for x in (out/'weights.sha256').read_text().splitlines()]
    assert hashes==backend.WEIGHTS
    # The encoder is frozen. Test embeddings are consulted only for exclusion.
    candidate=[key(r['question']) for r in allowed]
    if (out/'candidate_queries.npz').exists():
        with np.load(out/'candidate_queries.npz') as z:
            assert z['texts'].tolist()==list(dict.fromkeys(candidate))
            embeddings=dict(zip(z['texts'].tolist(),z['vectors'],strict=True))
        info=dict(model=backend.ENC,weights=hashes[0],dtype='torch.bfloat16',reused_screening_embeddings=True)
    else:
        model,tok,info=backend.load(backend.ENC)
        embeddings=backend.embed(model,tok,candidate,out,'candidate_queries')
    blocked={}
    for ns in groups:
        with np.load(BASE/'project'/ns/'queries.npz') as vectors:
            blocked.update(zip(vectors['texts'].tolist(),vectors['vectors'],strict=True))
    test_matrix=np.stack([blocked[key(r['question'])] for r in test])
    test_keys=[norm(x['question']) for x in test]
    seen=set(test_keys)
    candidates=[]
    audit=[]
    # Deterministic order, fixed before looking at any source or answer labels.
    order=sorted(allowed,key=lambda x:sha256(f"{SEED}/{x['ns']}/{x['index']}".encode()).digest())
    for r in order:
        q=norm(r['question'])
        lexical=[pair(q,t) for t in test_keys]
        sims=test_matrix@embeddings[key(r['question'])]
        nearest=int(np.argmax(sims))
        fields=dict(cosine=float(sims[nearest]),jaccard=max(v[0] for v in lexical),
                    sequence=max(v[1] for v in lexical))
        exclude=(q in seen or fields['cosine']>=MAX_COS or fields['jaccard']>=MAX_LEX or
                 fields['sequence']>=MAX_SEQUENCE)
        audit.append(dict(**r,**fields,nearest_test=test[nearest],excluded=exclude))
        if not exclude:
            candidates.append(r)
            seen.add(q)
    queue,dev={},{}
    for ns in groups:
        pool=[r for r in candidates if r['ns']==ns]
        print(ns,'eligible after exclusion',len(pool),flush=True)
        if len(pool)<N_DEV+1:
            raise ValueError('Insufficient disjoint data')
        # Development and support must also be distinct in meaning.
        dev[ns]=pool[:N_DEV]
        dmat=np.stack([embeddings[key(r['question'])] for r in dev[ns]])
        queue[ns]=[]
        for r in pool[N_DEV:]:
            if max(dmat@embeddings[key(r['question'])])>=MAX_COS:
                continue
            if any(j>=MAX_LEX or s>=MAX_SEQUENCE for j,s in
                   [pair(norm(r['question']),norm(t['question'])) for t in dev[ns]]):
                continue
            queue[ns].append(r)
            if len(queue[ns])==N_SUPPORT:
                break
        print(ns,'support after dev exclusion',len(queue[ns]),flush=True)
    count=min(map(len,queue.values()))
    if count<15:
        raise ValueError('Insufficient data even for a small pilot')
    queue={ns:items[:count] for ns,items in queue.items()}
    write(out/'screen.json',audit)
    for name,rows in [('support',queue),('dev',dev),('test',test)]:
        write(out/(name+'.json'),rows)
    write(out/'split.json',dict(seed=SEED,recorded=backend.now(),support_per_dialogue=count,
          dev_per_dialogue=N_DEV,test_size=len(test),model=info,thresholds=[MAX_COS,MAX_LEX,MAX_SEQUENCE],
          excluded=sum(v['excluded'] for v in audit),candidates=len(audit),seconds=perf_counter()-started,
          hashes={n:digest(out/n) for n in ('support.json','test.json','dev.json','screen.json','candidate_queries.npz')},
          code=digest(Path(__file__)),dataset=digest(SOURCE),original_protocol=digest(BASE/'protocol.json')))


if __name__=='__main__':
    split(Path(sys.argv[1]).resolve())
