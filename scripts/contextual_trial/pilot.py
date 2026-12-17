"""Friends only: 2x2 ablation with frozen first-run static/edge contexts."""
from pathlib import Path
from time import perf_counter
import sys
from common import *
import raw_index as raw
from switches import Replay,rank
from associative_memory.budget import count_tokens,tokenizer_fingerprint


def run(root):
    start=perf_counter()
    out=root/'switches'
    out.mkdir(exist_ok=True)
    prior=root.parent/'memorybench-friends-4b-20261214'
    plan=dict(time=now(),estimate='regression, not blind validation',namespace='friends',
              source='unchanged Embed-M first retrieval rows; no response notes or user feedback fields',
              training=239,test=61,top=5,cap=2000,bytes=16000,retention=.98,beta=.25,slots=1,k=1,
              arms=['static','original','activation','margin','both'],dev='9e89797278038a3105ab4b0573f7b0ee0b1d181958b8ed210dc653e65d0ea14b',
              hashes={n:digest(root/n) for n in ['contextual_usage.py','switches.py','raw_index.py','pilot.py',
                      'friends.train.json','friends.test.json','friends.similarity.npy']})
    write(out/'plan.json',plan)
    raw.cache(root,'friends','test')
    base,scores=raw.load(root,'friends','test')
    test=read(root/'friends.test.json')
    assert test==read(prior/'test.json')
    train=read(root/'friends.train.json')
    assert [(q['id'],q['logs']['embedder']['shown']) for q in train]==[(x['id'],x['shown']) for x in read(prior/'train.json')]
    old={r['id']:r['arms']['239'] for r in read(prior/'retrieval.json')}
    turns=raw.get_turns(root,'friends')
    docs={m:render(t) for m,t in turns.items()}
    pos={m:i for i,m in enumerate(docs)}
    replay=Replay(train)
    jobs={}
    rows=[]
    tok=tokenizer_fingerprint()
    for i,(q,ex) in enumerate(zip(base,test,strict=True)):
        idx=q['id']
        assert idx==ex['test_idx']
        direct,both,cold=replay.activate(q,scores[i],pos,1)
        arms={}
        for arm,votes,slots in [('static',{},0),('original',direct,0),('activation',both,0),
                                ('margin',direct,1),('both',both,1)]:
            order,extra=rank(q,scores[i],pos,votes,.25,slots)
            chosen=order[:5]
            text='\n'.join(docs[m] for m in chosen)
            n=count_tokens(text,tok)
            assert n<=2000 and len(text.encode())<=16000
            key=f'{idx}:'+sha256(text.encode()).hexdigest()
            if arm in ('static','original'):
                prev=old[idx]['static' if arm=='static' else 'usage']
                assert key==prev['key'] and chosen==prev['selected'],(idx,chosen,prev['selected'])
            req=dict(key=key,messages=prompt(text,ex['input_prompt']))
            assert jobs.setdefault(key,req)==req
            arms[arm]=dict(key=key,selected=chosen,tokens=n,extra=extra)
        rows.append(dict(id=idx,seeds=q['seeds'],cold=cold,direct=direct,arms=arms))
    used={}
    for line in (prior/'answers.jsonl').read_text(encoding='utf8').splitlines():
        for r in json.loads(line)['rows']:
            if r['key'] in jobs:
                assert r['messages']==jobs[r['key']]['messages']
                used[r['key']]=r
    wait=[r for k,r in jobs.items() if k not in used]
    write(out/'retrieval.json',rows)
    write(out/'requests.json',list(jobs.values()))
    write(out/'pending.json',wait)
    write(out/'reused.json',used)
    write(out/'sealed.json',dict(time=now(),seconds=perf_counter()-start,old_hash=digest(prior/'answers.jsonl'),
          hashes={f:digest(out/f) for f in ['plan.json','requests.json','pending.json','retrieval.json','reused.json']}))
    print('sealed',len(rows),len(jobs),len(used),len(wait),flush=True)
    for name in plan['arms']:
        print(name,'changed sets vs static',sum(set(r['arms'][name]['selected'])!=set(r['arms']['static']['selected']) for r in rows),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
