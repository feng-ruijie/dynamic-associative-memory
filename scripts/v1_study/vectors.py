"""Embed only visible queries and observations, with no ground truth supplied."""
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json,sys

import numpy as np


def digest(p):
    with p.open('rb') as f:
        return __import__('hashlib').file_digest(f,'sha256').hexdigest()


def run(root):
    t=perf_counter()
    cfg=json.loads((root/'vectors.lock.json').read_bytes())
    assert not (root/'answers.json').exists()
    assert cfg['input']==digest(root/'texts.json') and cfg['code']==digest(Path(__file__))
    src=json.loads((root/'texts.json').read_bytes())
    import torch,transformers
    from transformers import AutoModel,AutoTokenizer
    folder=Path('.local/scnet_models')/cfg['model']
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True,padding_side='left')
    engine=AutoModel.from_pretrained(folder,local_files_only=True,device_map={'':0},dtype=torch.bfloat16,
                                       attn_implementation='eager').eval()
    assert next(engine.parameters()).dtype==torch.bfloat16
    load=perf_counter()-t
    strings=src['texts']
    order=sorted(range(len(strings)),key=lambda i:len(strings[i]))
    vectors=np.empty((len(order),engine.config.hidden_size),dtype='<f4')
    lengths=np.empty(len(order),dtype='i4')
    timing=[]
    size=cfg['batch']
    for j in range(0,len(order),size):
        pos=order[j:j+size]
        texts=[strings[i] for i in pos]
        before=perf_counter()
        x=tokenizer(texts,padding=True,truncation=False,return_tensors='pt').to(engine.device)
        assert x.input_ids.shape[1]<=cfg['window']
        assert bool(x.attention_mask[:,-1].all())
        with torch.inference_mode():
            v=engine(**x,use_cache=False).last_hidden_state[:,-1].float().cpu().numpy()
        assert np.isfinite(v).all() and (np.linalg.norm(v,axis=1)>0).all()
        vectors[pos]=v/np.linalg.norm(v,axis=1,keepdims=True)
        lengths[pos]=x.attention_mask.sum(axis=1).cpu().numpy()
        timing.append(dict(start=j,n=len(pos),seconds=perf_counter()-before,width=int(x.input_ids.shape[1])))
        if j%(size*20)==0:
            print(j,len(order),round(perf_counter()-t,2),flush=True)
    path=root/'vectors.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,x=vectors,n=lengths)
    report=dict(done=datetime.now().astimezone().isoformat(),seconds=perf_counter()-t,model_seconds=load,
            n=len(order),dimension=vectors.shape[1],input_tokens=int(lengths.sum()),output_tokens=0,
            max_input=int(lengths.max()),truncated=0,embedding=True,model=cfg['model'],dtype='torch.bfloat16',
            weights=digest(folder/'model.safetensors'),tokenizer=digest(folder/'tokenizer.json'),
            transformers=transformers.__version__,torch=torch.__version__,device=torch.cuda.get_device_name(0),
            output=digest(path),lock=digest(root/'vectors.lock.json'),api_cny=0,batches=timing)
    with (root/'vector.done.json').open('x') as f:
        json.dump(report,f)
    print(len(order),report['seconds'],report['input_tokens'],flush=True)


if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
