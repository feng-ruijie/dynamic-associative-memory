"""Frozen Friends corpus and queries for a controlled, full-split usage experiment."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import lzma
import re
import sys
import numpy as np


def now():
    return datetime.now().astimezone().isoformat()


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p,obj):
    with p.open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        f.write('\n')


def inputs(folder):
    spec=read(folder/'protocol.json')
    assert spec['row_filter'] is None and all(digest(folder/k)==v for k,v in spec['stage_inputs'].items())
    train=read(folder/'train.json')
    test=read(folder/'test.json')
    assert len(train)==239 and len(test)==61
    assert all(set(r)=={'test_idx','input_prompt'} for r in test)
    assert len({r['id'] for r in train}|{r['test_idx'] for r in test})==300
    return spec,train,test


def corpus(folder):
    text=lzma.decompress((folder/'corpus.txt.xz').read_bytes()).decode('utf8')
    assert sha256(text.encode()).hexdigest()=='e195360e52f3443f5b9aa8cc53421ff30c3e4088436547c69a7c798db9ab8bb2'
    sections=re.split(r'(?m)^\[Date: (.*?), Session #(\d+)\][ \t]*\r?$',text)
    assert not sections[0].strip() and len(sections)==1+788*3
    turns={}
    nonspoken=[]
    for s in range(788):
        date,session,body=sections[1+3*s:4+3*s]
        assert int(session)==s+1
        for index,line in enumerate(body.strip().split('\n'),1):
            mid=f'D{session}:{index}'
            speaker,sep,content=line.partition(':')
            if not sep:
                nonspoken.append(dict(id=mid,text=line))
                continue
            turns[mid]=dict(date=date,session=int(session),turn=index,speaker=speaker.strip(),text=content.strip())
    assert {t['session'] for t in turns.values()}==set(range(1,789))
    return turns,nonspoken


def render(t):
    return (f"{t['date']}, Session #{t['session']} Turn {t['turn']}\n"
            f"Speaker {t['speaker']}says : {t['text']}")


def body(r):
    return r['input_prompt'].rsplit('[Question]',1)[1].split('[Answer]')[0].strip()


def build(folder):
    import usage_bf16_build as backend
    import torch
    start=perf_counter()
    spec,train,test=inputs(folder)
    assert (folder/'weights.exit').read_text().strip()=='0'
    assert [r.split()[0] for r in (folder/'weights.sha256').read_text().splitlines()]==backend.WEIGHTS
    turns,nonspoken=corpus(folder)
    assert all(len(set(r['shown']))==5 and set(r['shown'])<=turns.keys() for r in train)
    write(folder/'turns.json',turns)
    write(folder/'nonspoken.json',nonspoken)
    documents=[render(t) for t in turns.values()]
    queries=['Instruct: Given a question, retrieve passages that contain evidence to answer it.\nQuery: '+body(r)
             for r in test]
    texts=documents+queries
    print(now(),len(documents),'turns',len(queries),'queries',len(nonspoken),'non-speech lines',flush=True)
    model,tok,info=backend.load(backend.ENC)
    ordered=sorted(range(len(texts)),key=lambda i:len(texts[i]))
    vectors=None
    used=0
    longest=0
    max_padded=0
    with (folder/'embedding.jsonl').open('x') as f:
        for offset in range(0,len(texts),128):
            idx=ordered[offset:offset+128]
            batch=tok([texts[i] for i in idx],padding=True,truncation=False,return_tensors='pt').to(model.device)
            lens=batch.attention_mask.sum(dim=1).tolist()
            assert max(lens)<=4096 and batch.attention_mask[:,-1].all()
            t0=perf_counter()
            with torch.inference_mode():
                raw=model(**batch,use_cache=False).last_hidden_state[:,-1].float().cpu().numpy()
            norms=np.linalg.norm(raw,axis=1,keepdims=True)
            assert np.isfinite(raw).all() and (norms>0).all()
            if vectors is None:
                vectors=np.empty((len(texts),raw.shape[1]),dtype=np.float32)
            vectors[idx]=raw/norms
            used+=sum(lens)
            longest=max(longest,max(lens))
            max_padded=max(max_padded,int(batch.input_ids.shape[1]))
            f.write(json.dumps(dict(idx=idx,input_tokens=lens,seconds=perf_counter()-t0,time=now()))+'\n')
            f.flush()
            if offset%2048==0 or offset+len(idx)==len(texts):
                print(now(),offset+len(idx),'/',len(texts),'elapsed',round(perf_counter()-start,2),flush=True)
    np.save(folder/'vectors.npy',vectors,allow_pickle=False)
    write(folder/'build.json',dict(finished=now(),seconds=perf_counter()-start,model=info,turns=len(turns),
          sessions=788,nonspoken=len(nonspoken),test_queries=len(queries),input_tokens=used,output_tokens=0,
          max_input=longest,max_padded=max_padded,limit=4096,api_calls=0,
          hashes={k:digest(folder/k) for k in ('protocol.json','turns.json','vectors.npy','embedding.jsonl',
                  'weights.sha256','usage_bf16_build.py','build.py')}))


if __name__=='__main__':
    build(Path(sys.argv[1]).resolve())
