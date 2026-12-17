"""Grade only reader replies never previously judged for that exact test ID."""
import sys
from pathlib import Path
from time import perf_counter
if __package__:
    from scripts.contextual_trial import grade
    from scripts.friends_bench import infer
    from scripts.contextual_trial.common import *
else:
    import grade,infer
    from common import *

OLD='dialsim-trace-holdout-20261214'
NAMES=('bigbang','theoffice')


def work(folder,ns):
    d=folder/ns
    prior=folder.parent/OLD/ns
    assert read(d/'refs.json')==read(prior/'refs.json')
    jobs,cached,mapping=grade.tasks(folder,ns,ns)
    assert not cached
    earlier={r['key']:r for batch in infer.lines(prior/'judge27.jsonl') for r in batch['rows']}
    previous={}
    pending=[]
    for j in jobs:
        if j['key'] in earlier:
            row=earlier[j['key']]
            assert j['messages']==row['messages']
            previous[j['key']]=row
        else:
            pending.append(j)
    return pending,previous,mapping


def main(folder):
    import usage_bf16_build as backend
    start=perf_counter()
    assert (folder/'answer.exit').read_text().strip()=='0'
    packs={}
    for ns in NAMES:
        d=folder/ns
        assert digest(d/'answers.jsonl')==read(d/'answered.json')['hashes']['answers.jsonl']
        if not (d/'refs.json').exists():
            write(d/'refs.json',read(folder.parent/OLD/ns/'refs.json'))
        queue,old,mapping=work(folder,ns)
        write(d/'grade-lock.json',dict(time=now(),jobs=len(queue),cached=len(old),
            answered=digest(d/'answered.json'),code=digest(Path(__file__))))
        packs[ns]=queue,old,mapping
        print(ns,len(queue),'new',len(old),'reused',flush=True)
    model,tok,info=backend.load('Qwen3.8-27B')
    info.update(loading=perf_counter()-start,thinking=False,greedy=True,api_calls=0)
    for ns,(queue,old,mapping) in packs.items():
        d=folder/ns
        t0=perf_counter()
        infer.generate(d,model,tok,queue,'judge27',1024,8)
        responses={r['key']:r for b in infer.lines(d/'judge27.jsonl') for r in b['rows']}
        assert len(responses)==len(queue) and responses.keys().isdisjoint(old)
        responses.update(old)
        results={k:{mode:True if key=='exact' else infer.parse(responses[key]['text'])
                    for mode,key in ballot.items()} for k,ballot in mapping.items()}
        write(d/'verdict.json',results)
        write(d/'graded.json',dict(time=now(),seconds=perf_counter()-t0,model=info,hashes={
            k:digest(d/k) for k in ['grade-lock.json','answered.json','judge27.jsonl','verdict.json']}))
        print(ns,'complete',now(),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
