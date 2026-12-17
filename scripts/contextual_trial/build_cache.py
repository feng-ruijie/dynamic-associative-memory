"""Build immutable BF16 retrieval features without any generation or scoring."""
from common import *
import numpy as np
import sys
from time import perf_counter
import usage_bf16_build as backend


def cache(folder,ns,model,tok,info):
    import torch
    start=perf_counter()
    turns,skipped=parse((folder/(ns+'.txt')).read_text(encoding='utf8'))
    train=read(folder/(ns+'.train.json'))
    test=read(folder/(ns+'.test.json'))
    assert all(set(r)=={'test_idx','input_prompt'} for r in test)
    docs=[render(t) for t in turns.values()]
    prefix='Instruct: Given a question, retrieve passages that contain evidence to answer it.\nQuery: '
    texts=docs+[prefix+question(r['prompt']) for r in train]+[prefix+question(r['input_prompt']) for r in test]
    assert len(texts)==len(docs)+300
    old=folder.parent/'memorybench-friends-4b-20261214'
    reuse=ns=='friends'
    if reuse:
        assert turns==read(old/'turns.json') and test==read(old/'test.json')
        assert digest(old/'vectors.npy')==read(old/'build.json')['hashes']['vectors.npy']
        v=np.load(old/'vectors.npy',allow_pickle=False)
        matrix=np.empty((len(texts),v.shape[1]),dtype=np.float32)
        matrix[:len(docs)]=v[:len(docs)]
        matrix[-len(test):]=v[-len(test):]
        idx=range(len(docs),len(docs)+len(train))
    else:
        idx=range(len(texts))
        matrix=None
    ordered=sorted(idx,key=lambda i:len(texts[i]))
    log=[]
    for offset in range(0,len(ordered),128):
        pick=ordered[offset:offset+128]
        batch=tok([texts[i] for i in pick],padding=True,truncation=False,return_tensors='pt').to(model.device)
        lengths=batch.attention_mask.sum(dim=1).tolist()
        assert max(lengths)<=4096 and batch.attention_mask[:,-1].all()
        before=perf_counter()
        with torch.inference_mode():
            raw=model(**batch,use_cache=False).last_hidden_state[:,-1].float().cpu().numpy()
        if matrix is None:
            matrix=np.empty((len(texts),raw.shape[1]),dtype=np.float32)
        matrix[pick]=raw/np.linalg.norm(raw,axis=1,keepdims=True)
        log.append(dict(time=now(),indices=pick,tokens=lengths,seconds=perf_counter()-before))
        if offset%4096==0:print(now(),ns,offset,len(ordered),flush=True)
    assert np.allclose(np.linalg.norm(matrix,axis=1),1.,atol=.0001)
    np.save(folder/(ns+'.npy'),matrix,allow_pickle=False)
    np.save(folder/(ns+'.similarity.npy'),matrix[len(docs):]@matrix[:len(docs)].T,allow_pickle=False)
    write(folder/(ns+'.build.json'),dict(finished=now(),seconds=perf_counter()-start,model=info,
          sessions=len(set(t['session'] for t in turns.values())),turns=len(docs),train=len(train),test=len(test),
          skipped=skipped,reused_friends_documents_and_test=reuse,embedding_in=sum(sum(x['tokens']) for x in log),
          batches=log,hashes={n:digest(folder/n) for n in [ns+'.npy',ns+'.similarity.npy',ns+'.train.json',
                                                          ns+'.test.json',ns+'.txt']}))


if __name__=='__main__':
    folder=Path(sys.argv[1]).resolve()
    start=perf_counter()
    manifest=read(folder/'manifest.json')
    assert all(digest(folder/n)==h for n,h in manifest['inputs'].items())
    assert [l.split()[0] for l in (folder/'weights.sha256').read_text().splitlines()]==backend.WEIGHTS
    model,tok,info=backend.load(backend.ENC)
    info.update(load_seconds=perf_counter()-start,api_calls=0)
    for ns in manifest['corpora']:
        cache(folder,ns,model,tok,info)
    print('finished',now())
