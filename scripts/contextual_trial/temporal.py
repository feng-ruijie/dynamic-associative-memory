"""Additional post-hoc time-aware context check. Never read QA labels here."""
from collections import defaultdict
from time import perf_counter
import numpy as np,sys
if __package__:
    from .common import *
else:
    from common import *
from associative_memory.budget import count_tokens,tokenizer_fingerprint


def dates(s):
    return re.findall(r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}\b',s)


def expand(turns, selected, scores, date, tok):
    ids=list(selected)
    same=[m for m,t in turns.items() if t['date']==date and m not in selected]
    by_rank=sorted(same,key=lambda m:(-float(scores[m]),m))
    text='\n'.join(render(turns[m]) for m in ids)
    for m in by_rank[:30]:
        proposal=text+'\n'+render(turns[m])
        if len(proposal.encode())<=16000 and count_tokens(proposal,tok)<=2000:
            ids.append(m)
            text=proposal
    return ids,text


def run(root):
    start=perf_counter()
    folder=root/'temporal'
    folder.mkdir(exist_ok=True)
    source=root.parent/'memorybench-friends-4b-20261214'
    questions=read(root/'friends.test.json')
    sim=np.load(root/'friends.similarity.npy',mmap_mode='r',allow_pickle=False)[-len(questions):]
    turns=read(source/'turns.json')
    assert len(questions)==61 and sim.shape==(61,len(turns))
    plan=dict(time=now(),arms=['temporal'],scope='Exploratory diagnostic after observing explicit dates '
              'in all question bodies. Append up to 30 additional turns with the date in the question body, '
              'by dense similarity. Original top five first, 2000-token cap. All 61 questions.',
              code=digest(Path(__file__)),vectors=digest(root/'friends.similarity.npy'))
    write(folder/'plan.json',plan)
    tok=tokenizer_fingerprint()
    rows=[]
    jobs=[]
    for i,(q,r) in enumerate(zip(questions,read(source/'retrieval.json'),strict=True)):
        idx=q['test_idx']
        assert r['id']==idx
        date,=dates(question(q['input_prompt']))
        base=r['arms']['239']['static']['selected']
        selected,text=expand(turns,base,dict(zip(turns,sim[i])),date,tok)
        key=f'{idx}:'+sha256(text.encode()).hexdigest()
        jobs.append(dict(key=key,messages=prompt(text,q['input_prompt'])))
        rows.append(dict(id=idx,arms=dict(temporal=dict(key=key,selected=selected,tokens=count_tokens(text,tok),date=date))))
    prev=read(root/'context/requests.json')
    prev_keys={r['key'] for r in prev}
    needed=[j for j in jobs if j['key'] not in prev_keys]
    if len(needed)<len(jobs):
        for j in jobs:
            if j['key'] in prev_keys:
                print('same input as another arm',j['key'],flush=True)
    # Each ID gets its own generation even if the extra context is empty.
    for k,value in [('requests',jobs),('pending',jobs),('reused',{}),('retrieval',rows)]:
        write(folder/(k+'.json'),value)
    write(folder/'sealed.json',dict(time=now(),seconds=perf_counter()-start,
        hashes={f:digest(folder/f) for f in ['plan.json','requests.json','pending.json','retrieval.json','reused.json']}))
    print('sealed',len(rows),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
