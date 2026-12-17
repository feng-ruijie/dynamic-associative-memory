"""Test context sensitivity on the same 61 questions with the same reader."""
from time import perf_counter
from pathlib import Path
from random import Random
import json,sys
import numpy as np
from associative_memory.budget import count_tokens,tokenizer_fingerprint
if __package__:
    from .common import *
else:
    from common import *


def make(turns,selected,history,matrix,i,neg,tokenizer):
    q=matrix[len(history)+i,:len(history)]
    nearest=int(np.argmax(q))
    ids=list(selected)
    result={}
    docs={m:render(turns[m]) for m in ids}
    def pack(extra):
        lines=[docs[m] for m in ids]
        for v in extra:
            if len(('\n'.join(lines+[v])).encode())<=16000 and count_tokens('\n'.join(lines+[v]),tokenizer)<=2000:
                lines.append(v)
        return '\n'.join(lines)
    result['empty']=('',[],None)
    result['static']=(pack([]),list(ids),None)
    extra=[]
    for distance in (1,2,3):
        for m in ids:
            s,n=m.split(':')
            for off in (distance,-distance):
                z=s+':'+str(int(n)+off)
                if z not in ids and z in turns and z not in extra:
                    extra.append(z)
    window=pack([render(turns[m]) for m in extra])
    result['neighbors']=(window,ids+[m for m in extra if render(turns[m]) in window],None)
    for mode,index in [('related',nearest),('random',neg)]:
        previous=history[index]
        old='Earlier interaction (answer may be fallible):\n'+previous['prompt']+'\nAssistant: '+previous['logs']['embedder']['reply']
        joined=pack([old])
        assert joined.endswith(old)
        result[mode]=(joined,ids,dict(id=previous['id'],similarity=float(q[index])))
    return result


def run(root):
    folder=root/'context'
    folder.mkdir(exist_ok=True)
    start=perf_counter()
    old=root.parent/'memorybench-friends-4b-20261214'
    assert (root/'switch_judge.exit').read_text().strip()=='0'
    train=read(root/'friends.train.json')
    test=read(root/'friends.test.json')
    turns=read(old/'turns.json')
    assert len(test)==61 and len(train)==239 and all(set(r)=={'test_idx','input_prompt'} for r in test)
    matrix=np.load(root/'questions.npy',allow_pickle=False)
    goldfree=read(old/'retrieval.json')
    plan=dict(time=now(),purpose='Post hoc check of context utility on the already studied Friends questions. '
              'No fitting, answer repair, retries, answer keys or test logs in added context.',
              design='Compare no evidence, original top five, original plus up to three neighbors in each direction, '
              'original plus first recorded Embed-M reply and prompt to nearest training query, and original plus '
              'random training interaction. All 239 train and 61 test records included, no deduplication.',
              first_turn_only=True,arms=['empty','static','neighbors','related','random'],seed=20261214,
              cap=2000,bytes=16000,reader='4B BF16',judge='same two frozen 27B rubrics',
              code=digest(Path(__file__)),vectors=digest(root/'questions.npy'),source=digest(old/'retrieval.json'),
              train=digest(root/'friends.train.json'),test=digest(root/'friends.test.json'))
    write(folder/'plan.json',plan)
    rng=Random(plan['seed'])
    jobs={}
    rows=[]
    tok=tokenizer_fingerprint()
    for i,(q,r) in enumerate(zip(test,goldfree,strict=True)):
        idx=q['test_idx']
        assert idx==r['id']
        s=r['arms']['239']['static']
        group=make(turns,s['selected'],train,matrix,i,rng.randrange(len(train)),tok)
        variants={}
        for name,(text,selected,h) in group.items():
            n=count_tokens(text,tok)
            assert n<=2000 and len(text.encode())<=16000
            key=f'{idx}:'+sha256(text.encode()).hexdigest()
            if name=='static':
                assert s['key']==key
            job=dict(key=key,messages=prompt(text,q['input_prompt']))
            assert jobs.setdefault(key,job)==job
            variants[name]=dict(key=key,selected=selected,history=h,tokens=n)
        rows.append(dict(id=idx,arms=variants))
    used={}
    for line in (old/'answers.jsonl').read_text(encoding='utf8').splitlines():
        for r in json.loads(line)['rows']:
            if r['key'] in jobs:
                assert r['messages']==jobs[r['key']]['messages']
                used[r['key']]=r
    pending=[r for k,r in jobs.items() if k not in used]
    for name,obj in [('requests',list(jobs.values())),('pending',pending),('reused',used),('retrieval',rows)]:
        write(folder/(name+'.json'),obj)
    write(folder/'sealed.json',dict(time=now(),seconds=perf_counter()-start,old_hash=digest(old/'answers.jsonl'),
          hashes={f:digest(folder/f) for f in ['plan.json','requests.json','pending.json','retrieval.json','reused.json']}))
    print('sealed',len(rows),len(jobs),len(used),len(pending),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
