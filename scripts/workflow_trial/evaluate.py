"""Recompute and score a frozen task-resumption test with cluster-paired uncertainty."""
import csv, io, json
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from . import encode,predict,freeze
from .freeze import RUN, ROOT, sha, save
from .encode import read
from associative_memory import workflow_rank as wr, workflow_route as route

DEST=ROOT/'benchmarks/reproduction/experiments/workflow-tool-return-20261214.json'
FIXED='54c7d38a6a9a1b94f21fdc1eb028099c6e50cd7bcf723755bdf0f806510a86ab'


def interval(values,groups,reps=10000,seed=20261214):
    block=defaultdict(list)
    for v,g in zip(values,groups,strict=True):
        block[g].append(v)
    sums=np.array([sum(s) for s in block.values()])
    lengths=np.array([len(s) for s in block.values()])
    rng=np.random.default_rng(seed)
    scores=[]
    for size in range(0,reps,500):
        draw=rng.integers(0,len(block),size=(min(500,reps-size),len(block)))
        scores.extend((sums[draw].sum(axis=1)/lengths[draw].sum(axis=1)).tolist())
    return np.percentile(scores,[2.5,97.5]).tolist()


def summarize(rows,uncertainty=False):
    scores={k:[x['score'][k] for x in rows] for k in rows[0]['score']}
    out={}
    for name,v in scores.items():
        delta=[a-b for a,b in zip(scores['dynamic'],v,strict=True)]
        out[name]=dict(correct=sum(v),pct=100*mean(v),
                       dynamic_minus_points=100*mean(delta),
                       wins=sum(d>0 for d in delta),losses=sum(d<0 for d in delta))
        if uncertainty:
            out[name]['delta95_points']=interval([100*x for x in delta],[x['session'] for x in rows])
    return dict(n=len(rows),clusters=len(set(r['session'] for r in rows)),methods=out)


def verify_features(group):
    cases=read(RUN/(group+'.inputs.json'))
    meta=read(RUN/(group+'.build.json'))
    assert meta['inputs']==sha(RUN/(group+'.inputs.json'))
    assert meta['output']==sha(RUN/(group+'.sim.json'))
    assert meta['code']==sha(Path(encode.__file__))
    assert meta['vectors']==sha(RUN/(group+'.npy'))
    vectors=np.load(RUN/(group+'.npy'),mmap_mode='r',allow_pickle=False)
    sims=read(RUN/(group+'.sim.json'))
    seqs=[encode.texts(x) for x in cases]
    order={s:i for i,s in enumerate(dict.fromkeys(s for row in seqs for s in row))}
    assert len(order)==meta['unique']==len(vectors)
    assert np.max(abs(np.linalg.norm(vectors,axis=1)-1))<1.e-5
    assert sorted(i for batch in meta['batches'] for i in batch['ids'])==list(range(len(order)))
    assert sum(sum(b['lengths']) for b in meta['batches'])==meta['input_tokens']
    assert max(max(b['lengths']) for b in meta['batches'])==meta['max_length']<=4096
    for row,texts in zip(cases,seqs,strict=True):
        v=vectors[[order[t] for t in texts[1:]]] @ vectors[order[texts[0]]]
        assert np.max(abs(v-sims[row['id']]))<1.e-5
    return cases,sims,{k:v for k,v in meta.items() if k!='batches'}


def audit():
    assert (RUN/'predict.exit').read_text().strip()=='0' and (RUN/'encode.exit').read_text().strip()=='0'
    assert sha(RUN/'frozen.json')==FIXED
    metadata=read(RUN/'frozen.json')
    receipt=read(RUN/'predicted.json')
    assert receipt['lock']==FIXED and receipt['predictions']==sha(RUN/'rankings.jsonl')
    assert receipt['finished']>metadata['registered']
    assert all(sha(RUN/n)==h for n,h in metadata['files'].items())
    assert all(sha(RUN/n)==h for n,h in metadata['dev'].items())
    for module in (predict,wr,route):
        assert sha(Path(module.__file__))==metadata['files'][Path(module.__file__).name]
    assert read(RUN/'encoding.json')['model']['dtype']=='torch.bfloat16'
    assert sha(freeze.SOURCE)==freeze.CHECKSUM
    train,_,traincost=verify_features('dev')
    cases,sims,testcost=verify_features('hold')
    cfg=read(RUN/'params.json')
    predictions=[json.loads(line) for line in (RUN/'rankings.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(cases)==len(predictions)==receipt['cases']==455
    assert len(train)==189
    assert not {x['id'] for x in train}&{x['id'] for x in cases}
    for i,(case,p) in enumerate(zip(cases,predictions,strict=True)):
        assert set(case)=={'query','id','tools','history'}
        for episode in case['history']:
            for turn in episode:
                assert set(turn)=={'message','actions'} and all(set(a)=={'name','keys'} for a in turn['actions'])
        rebuilt=predict.rank(case,sims[case['id']],cfg)
        assert p['id']==case['id'] and p['top']==rebuilt['top'] and p['shuffled']==rebuilt['shuffled']
        for name,ranking in p['scores'].items():
            reranked=rebuilt['scores'][name]
            assert [k for k,_ in reranked]==[k for k,_ in ranking]
            assert np.allclose([v for _,v in ranking],[v for _,v in reranked],rtol=0.,atol=1e-8)
        if (i+1)%100==0:
            print('replayed',i+1,flush=True)
    return cases,predictions,dict(dev=traincost,hold=testcost)


def score():
    t=perf_counter()
    cases,predictions,workload=audit()
    freeze.freeze()
    dev=read(RUN/'dev.targets.json')
    y={r['id']:r for r in read(RUN/'hold.targets.json')}
    assert len(y)==len(cases)
    assert not {x['session'] for x in dev}&{r['session'] for r in y.values()}
    assert not {x['source'] for x in dev}&{r['source'] for r in y.values()}
    examples=[]
    for c,p in zip(cases,predictions,strict=True):
        actual=y[c['id']]
        assert set(p['top'].values())<=set(c['tools']) and actual['actual'] in c['tools']
        scored={k:int(v==actual['actual']) for k,v in p['top'].items()}
        scored['shuffled_mean']=mean(int(k==actual['actual']) for k in p['shuffled'])
        examples.append(dict(id=c['id'],session=actual['session'],truth=actual['actual'],
                       multiple=actual['prior_task_options']>1,case_sensitive_literal=actual['role'],
                       single_action=actual['n_calls']==1,options=len(c['tools']),score=scored))
    save(RUN/'evaluated.json',examples)
    main=summarize(examples,True)
    subgroups={}
    for k in ('multiple','case_sensitive_literal','single_action'):
        for on in [True,False]:
            part=[r for r in examples if r[k]==on]
            if part:
                subgroups[k+'_'+str(on)]=summarize(part)
    csvbuf=io.StringIO(newline='')
    writer=csv.writer(csvbuf)
    writer.writerow(['id','session','options','multiple_tools_in_task','single_action','truth',
                     *predictions[0]['top'].keys(),'shuffled_fraction_correct'])
    def field(t):
        return "'"+t if t.lstrip().startswith(('=','+','-','@')) else t
    for x,p in zip(examples,predictions,strict=True):
        writer.writerow([x['id'],x['session'],x['options'],x['multiple'],x['single_action'],field(x['truth']),
                         *[field(z) for z in p['top'].values()],x['score']['shuffled_mean']])
    review=RUN/'tools.csv'
    data=csvbuf.getvalue().encode('utf-8-sig')
    if review.exists():
        assert review.read_bytes()==data
    else:
        review.write_bytes(data)
    protocol=read(RUN/'frozen.json')
    files=[x for x in RUN.iterdir() if x.is_file()]
    code=[Path(wr.__file__),Path(route.__file__),*Path(__file__).resolve().parent.glob('*.py')]
    result=dict(status='complete, custom offline resumption replay',recorded=datetime.now().astimezone().isoformat(),
        check_seconds=perf_counter()-t,protocol=protocol,construction=read(RUN/'data.json'),
        data='https://github.com/Cantaloupe-M/Mem2ActBench/tree/c935c65be9aa19c930b60657c0c4b2b7ea13a34a/Mem2ACTBench',
        evaluation=main,subgroups=subgroups,encoder=read(RUN/'encoding.json'),
        feature_cost=workload,dev_fit_seconds=sum(read(RUN/p)['seconds'] for p in
            ['dev-ranking-v1.json','dev-ranking-v2.json']),inference=read(RUN/'predicted.json'),
        new_api_calls=0,new_api_cny=0,invoked_candidate_tools=0,
        interpretation=['First call of the observed return, not execution success or full parameter recovery. '
          'Top one name only. Query and history represented with identical precomputed vectors. No text-model decoding. '
          'History positions of episodes never input as a score. Ordering within an episode is available.',
          'Dynamic augments the same content and count features with activation between requests and tools that '
          'co-occurred in the visible past. Each global scoring head fitted on development sessions only. '
          'The no_links variant applies the exact same dynamic coefficients with only association features removed. '
          'Shuffled results average 50 permutations, not additional independent cases.',
          'Reordered fragments are a custom derived benchmark, not observed user interruptions or an official '
          'Mem2ActBench score. Multiple application calls following one user message can be equally reasonable. '
          'Answerability depends on prior tool use. Number of prior items may reveal source structure. '
          'Features are developmental proxies for workflow reuse, not an online randomized experiment.',
          'First archive command included a nonexistent wildcard; final archive explicitly named all files and '
          'was verified independently. No model rerolls.'],
        artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)},
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(code)})
    if DEST.exists():
        for name in ('recorded','check_seconds'):
            result[name]=read(DEST)[name]
    save(DEST,result)
    for k,z in main['methods'].items():
        print(k,round(z['correct'],2),round(z['pct'],2),round(z['dynamic_minus_points'],2),
              z['wins'],z['losses'],[round(n,2) for n in z['delta95_points']])
    print(sha(DEST))


if __name__=='__main__':
    assert __debug__
    score()
