"""Build a static index for historical response texts shared across all comparison arms."""
from collections import defaultdict
from time import perf_counter
import sys
import numpy as np
if __package__:
    from .common import *
    from associative_memory.recollection import Recollection,linked_selection
else:
    from common import *
    from recollection import Recollection,linked_selection


def notes(train,turns):
    sessions=defaultdict(list)
    for m,t in turns.items():
        sessions[t['session']].append(m)
    docs={}
    events=[]
    for row in train:
        active=[]
        for k,log in row['logs'].items():
            shown=log['shown']
            if k.endswith('_dialog'):
                shown=[m for sid in shown for m in sessions[sid]]
            note=Recollection(f"H{row['id']}/{k}",log['reply'],tuple(shown),int(log['score']==9))
            if note.accepted:
                active.append(note)
                docs[note.note_id]=note.text
        # The same problem can have multiple successful historical perspectives.
        events.append(linked_selection(str(row['id']),question(row['prompt']),row['logs']['embedder']['shown'],active))
    return docs,events


def build(folder):
    import usage_bf16_build as backend
    import torch
    started=perf_counter()
    model,tok,info=backend.load(backend.ENC)
    info['load_seconds']=perf_counter()-started
    for ns in read(folder/'manifest.json')['corpora']:
        start=perf_counter()
        train=read(folder/(ns+'.train.json'))
        turns,_=parse((folder/(ns+'.txt')).read_text(encoding='utf8'))
        docs,events=notes(train,turns)
        corpus=list(docs.values())
        vectors=[]
        batches=[]
        for i in range(0,len(corpus),32):
            batch=tok(corpus[i:i+32],padding=True,truncation=False,return_tensors='pt').to(model.device)
            lengths=batch.attention_mask.sum(dim=1).tolist()
            assert max(lengths)<=4096 and batch.attention_mask[:,-1].all()
            t0=perf_counter()
            with torch.inference_mode():
                v=model(**batch,use_cache=False).last_hidden_state[:,-1].float().cpu().numpy()
            batches.append(dict(start=i,input_tokens=lengths,seconds=perf_counter()-t0))
            vectors.append(v/np.linalg.norm(v,axis=1,keepdims=True))
        matrix=np.concatenate(vectors)
        assert np.isfinite(matrix).all()
        qvectors=np.load(folder/(ns+'.npy'),mmap_mode='r',allow_pickle=False)[-300:]
        scores=qvectors@matrix.T
        dest=folder/(ns+'.reply.npy')
        np.save(dest,scores,allow_pickle=False)
        write(folder/(ns+'.reply.json'),dict(finished=now(),seconds=perf_counter()-start,model=info,
              input_tokens=sum(sum(t['input_tokens']) for t in batches),output_tokens=0,api_calls=0,batches=batches,
              ids=list(docs),n=len(docs),events=len(events),vectors=digest(dest),
              code={f:digest(folder/f) for f in ['attribution.py','recollection.py','episode.py','contextual_usage.py']}))
        print(ns,len(docs),len(events),flush=True)


if __name__=='__main__':
    build(Path(sys.argv[1]).resolve())
