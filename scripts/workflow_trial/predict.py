"""Deterministic prediction from embeddings and history. Does not open targets."""
from pathlib import Path
import json,sys
from datetime import datetime
from hashlib import sha256
from time import perf_counter

if __package__:
    from associative_memory import workflow_rank as wr,workflow_route as route
else:
    import workflow_rank as wr,workflow_route as route


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def rank(case,similarities,model):
    memory=wr.WorkflowMemory(case['history'],case['tools'])
    q=case['query']
    evidence=memory.evidence(q,similarities)
    group=route.episodes(memory,q,similarities)
    weights=model['params']
    rankings={k:wr.rank(evidence,v['weights']) for k,v in weights.items()}
    rankings.update({k:wr.rank(evidence,{k:1.}) for k in ('tool','interaction','request','times')})
    routed=model['routed']
    for variant in ('content','linked'):
        rankings['route_'+variant]=route.route(group,routed['episode']['weights'],routed[variant]['weights'])
    # To isolate the learned signal, leave normal static evidence untouched.
    # The frequency control uses identical counts without contextual propagation.
    muted={k:v for k,v in weights['dynamic']['weights'].items() if k not in wr.ASSOCIATION}
    rankings['no_links']=wr.rank(evidence,muted)
    shuffled=[]
    for seed in model['seeds']:
        table=memory.evidence(q,similarities,shuffle=seed)
        assert all(all(table[k][f]==evidence[k][f] for f in wr.CONTENT+wr.FREQUENCY) for k in table)
        vote=wr.rank(table,weights['dynamic']['weights'])
        shuffled.append(vote[0][0])
    return dict(id=case['id'],top={k:v[0][0] for k,v in rankings.items()},
                scores=rankings,shuffled=shuffled,features=evidence)


def infer(root):
    started=perf_counter()
    lock=read(root/'frozen.json')
    assert all(sha(root/f)==h for f,h in lock['files'].items())
    assert not (root/'hold.targets.json').exists()
    cases=read(root/'hold.inputs.json')
    sim=read(root/'hold.sim.json')
    model=read(root/'params.json')
    assert {c['id'] for c in cases}==set(sim) and len(cases)==455
    path=root/'rankings.jsonl'
    with path.open('x',encoding='utf-8',newline='\n') as f:
        for i,c in enumerate(cases,1):
            r=rank(c,sim[c['id']],model)
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
            if i%100==0:
                print('predicted',i,flush=True)
    record=dict(finished=datetime.now().astimezone().isoformat(),seconds=perf_counter()-started,
        lock=sha(root/'frozen.json'),predictions=sha(path),cases=len(cases),api_calls=0,
        input_tokens=0,output_tokens=0,comment='Uses precomputed remote BF16 similarities. No tool is executed.')
    with (root/'predicted.json').open('x',encoding='utf8') as f:
        json.dump(record,f,ensure_ascii=False)
    print(record,flush=True)


if __name__=='__main__':
    infer(Path(sys.argv[1]).resolve())
