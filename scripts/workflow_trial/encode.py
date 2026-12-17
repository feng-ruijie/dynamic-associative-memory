"""Feature extraction only. No target labels and no API calls."""
import json,sys,re
from time import perf_counter
from pathlib import Path
from hashlib import sha256
from datetime import datetime
import numpy as np


def now():
    return datetime.now().astimezone().isoformat()


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p,obj):
    with p.open('x',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))


def words(t):
    clean=re.sub('([a-z])([A-Z])',r'\1 \2',t)
    return ' '.join(re.findall(r'[a-zA-Z0-9]+|[\u3400-\u9fff]',clean.lower()))


def texts(case):
    q='Instruct: Retrieve the activity that best supports the new request.\nQuery: '+case['query']
    out=[q]
    schema={name:set() for name in case['tools']}
    for group in case['history']:
        for turn in group:
            for a in turn['actions']:
                schema[a['name']].update(a['keys'])
    for tool in case['tools']:
        out.append('Tool: '+words(tool)+'\nParameters: '+', '.join(words(k) for k in sorted(schema[tool])))
    for group in case['history']:
        # Include every previous user turn, including those without a tool action.
        for turn in group:
            out.append(turn['message'])
            for action in turn['actions']:
                out.append(turn['message']+'\nTool: '+words(action['name'])+
                           '\nParameters: '+', '.join(words(k) for k in action['keys']))
        out.append('\n'.join(t['message'] for t in group))
    return out


def embed(out,name,model,tok):
    import torch
    start=perf_counter()
    source=out/f'{name}.inputs.json'
    items=read(source)
    assert digest(source)==read(out/'data.json')['versions'][name]['inputs']
    assert all(set(x)=={'id','query','history','tools'} for x in items)
    records=[texts(r) for r in items]
    distinct=list(dict.fromkeys(t for seq in records for t in seq))
    positions={t:i for i,t in enumerate(distinct)}
    order=sorted(range(len(distinct)),key=lambda i:len(distinct[i]))
    batches=[]
    matrix=None
    while order:
        size=64 if len(distinct[order[0]])<900 else 16
        chosen=order[:size]
        del order[:size]
        batch=tok([distinct[i] for i in chosen],padding=True,truncation=False,return_tensors='pt').to(model.device)
        counts=batch.attention_mask.sum(dim=1).tolist()
        assert max(counts)<=4096 and batch.attention_mask[:,-1].all()
        t=perf_counter()
        with torch.inference_mode():
            raw=model(**batch,use_cache=False).last_hidden_state[:,-1].float().cpu().numpy()
        if matrix is None:
            matrix=np.empty((len(distinct),raw.shape[1]),np.float32)
        matrix[chosen]=raw/np.linalg.norm(raw,axis=1,keepdims=True)
        batches.append(dict(ids=chosen,lengths=counts,seconds=perf_counter()-t))
        if len(batches)%50==0:print(now(),name,'remaining',len(order),flush=True)
    assert np.isfinite(matrix).all()
    sims={}
    for r,seq in zip(items,records,strict=True):
        sims[r['id']]=(matrix[[positions[t] for t in seq[1:]]]@matrix[positions[seq[0]]]).tolist()
    path=out/f'{name}.sim.json'
    write(path,sims)
    np.save(out/f'{name}.npy',matrix,allow_pickle=False)
    write(out/f'{name}.build.json',dict(done=now(),seconds=perf_counter()-start,unique=len(distinct),
          input_tokens=sum(sum(x['lengths']) for x in batches),max_length=max(max(x['lengths']) for x in batches),
          output_tokens=0,limit=4096,batches=batches,inputs=digest(source),output=digest(path),
          vectors=digest(out/f'{name}.npy'),code=digest(Path(__file__))))
    print(now(),name,'complete',len(items),len(distinct),flush=True)


def main(out):
    import usage_bf16_build as backend
    start=perf_counter()
    model,tok,info=backend.load(backend.ENC)
    write(out/'encoding.json',dict(start=now(),load_seconds=perf_counter()-start,model=info,api_calls=0))
    for name in ('dev','hold'):
        embed(out,name,model,tok)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
