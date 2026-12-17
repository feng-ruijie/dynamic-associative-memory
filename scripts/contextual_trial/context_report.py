"""Offline integrity and paired comparison of added context in DialSim-Friends."""
from collections import Counter
from pathlib import Path
from math import comb
from statistics import mean
from random import Random
import json,numpy as np
from . import prepare,context_check,temporal
from .common import *
from .verify_pilot import verify_case,previous,ROOT
from scripts.friends_bench import prepare as old
from associative_memory.budget import count_tokens,tokenizer_fingerprint

STUDY=ROOT/'benchmarks/reproduction/experiments/friends-context-check-20261214.json'
OUT=prepare.OUT


def compare(records,base):
    assert [r['idx'] for r in records]==[r['idx'] for r in base]
    metrics=dict(n=len(records),mean_tokens=mean(r['tokens'] for r in records),max_tokens=max(r['tokens'] for r in records),
            date_match=sum(r['date_found'] for r in records),changes=sum(x['key']!=y['key'] for x,y in zip(records,base)),
            output_limit=sum(r['finish']=='length' for r in records),
            visible_references=sum(r['visible_literal'] for r in records))
    for rating in ('official','strict'):
        def rate(group):
            correct=sum(x[rating] is True for x in group)
            return dict(n=len(group),correct=correct,pct=100*correct/len(group))
        diffs=[int(x[rating] is True)-int(y[rating] is True) for x,y in zip(records,base)]
        plus=diffs.count(1)
        minus=diffs.count(-1)
        n=plus+minus
        metrics[rating]=dict(**rate(records),win=plus,loss=minus,net_pp=100*mean(diffs),ties=diffs.count(0),
               invalid=sum(r[rating] is None for r in records),
               seen=rate([r for r in records if r['seen']]),novel=rate([r for r in records if not r['seen']]),
               exploratory_p=min(1.,2*sum(comb(n,i) for i in range(min(plus,minus)+1))/2**n))
    return metrics


def verify(folder):
    cases={}
    turns=read(old.OUT/'turns.json')
    refs=read(old.OUT/'grade-input.json')['refs']
    train,test=prepare.inputs('friends')
    assert train==read(folder/'friends.train.json') and test==read(folder/'friends.test.json')
    seen={question(r['prompt']) for r in train}
    matrix=np.load(folder/'questions.npy',allow_pickle=False)
    assert digest(folder/'questions.npy')=='84808a5e57dc0756d59eddbd03ff9f86a6b0258f6fb4ed14204c26af3a092fad'
    tok=tokenizer_fingerprint()
    rng=Random(20261214)
    maps={}
    costs={}
    plans={}
    for f in ['context','temporal']:
        child=folder/f
        plans[f]=read(child/'plan.json')
        assert plans[f]['code']==digest(Path(__file__).with_name('context_check.py' if f=='context' else 'temporal.py'))
        answers,labels,cost=verify_case(folder,f,'friends')
        costs[f]=dict(cost,retrieval_seconds=read(child/'sealed.json')['seconds'],
                      reader_seconds=read(child/'answered.json')['seconds'],
                      reader_model=read(child/'answered.json')['model'],judge_model=read(child/'graded.json')['model'])
        maps[f]=(read(child/'retrieval.json'),answers,labels)
    for i,(q,oldrow) in enumerate(zip(test,read(old.OUT/'retrieval.json'),strict=True)):
        idx=q['test_idx']
        body=question(q['input_prompt'])
        date,=temporal.dates(body)
        base=oldrow['arms']['239']['static']
        baseline=base['selected']
        contexts=context_check.make(turns,baseline,train,matrix,i,rng.randrange(len(train)),tok)
        for f in maps:
            group,answers,labels=maps[f]
            assert group[i]['id']==idx
            for m,info in group[i]['arms'].items():
                ids=info['selected']
                if m=='temporal':
                    assert ids[:len(baseline)]==baseline
                    assert all(turns[z]['date']==date for z in ids[len(baseline):])
                    ctx='\n'.join(render(turns[mid]) for mid in ids)
                else:
                    ctx,sel,metadata=contexts[m]
                    assert sel==ids and metadata==info['history']
                k=str(idx)+':'+sha256(ctx.encode()).hexdigest()
                assert info['key']==k and answers[k]['messages']==prompt(ctx,q['input_prompt'])
                assert count_tokens(ctx,tok)==info['tokens']<=2000 and len(ctx.encode())<=16000
                if m=='static':
                    assert base['key']==k
                ref=refs[str(idx)]
                def norm(s):
                    return ' '+' '.join(re.findall(r'\w+',s.casefold()))+' '
                cases.setdefault(m,[]).append(dict(idx=idx,question=body,arm=m,seen=body in seen,date=date,
                    date_found=any(turns[z]['date']==date for z in ids),visible_literal=norm(ref) in norm(ctx),
                    key=k,tokens=info['tokens'],selected=ids,previous_id=(info.get('history') or {}).get('id'),
                    reply=answers[k]['text'],finish=answers[k]['finish'],reference=ref,**labels[k]))
    assert set(cases)=={'static','empty','neighbors','related','random','temporal'}
    assert all(len(g)==61 for g in cases.values())
    return cases,costs,plans


def run():
    folder=OUT
    cases,costs,plans=verify(folder)
    table={k:compare(g,cases['static']) for k,g in cases.items()}
    details=folder/'context-review.csv'
    previous.save(details,previous.csv_bytes([r for g in cases.values() for r in g]))
    sources=[details,folder/'context-complete.tar.xz',folder/'questions.npy',folder/'friends.train.json',
             folder/'friends.test.json',folder/'context_check.py',folder/'temporal.py']
    for sub in ('context','temporal'):
        sources.extend(p for p in (folder/sub).iterdir() if p.is_file())
    sources.extend(folder/(stem+'.'+suffix) for stem in ['context_answer','context_retrieve','temporal_answer',
                    'temporal_retrieve','joint_judge'] for suffix in ['exit','log'])
    assert all(p.read_text().strip()=='0' for p in sources if p.suffix=='.exit')
    log=(folder/'joint_judge.log').read_text(encoding='utf8')
    limit=[dict(condition=k,id=x['idx'],stop=x['finish']) for k,rs in cases.items()
           for x in rs if x['finish']!='eos']
    matched=sorted({x['id'] for x in limit})
    anomalies=dict(reader_limits=limit,oom_splits=log.count('OOM before generation returned; splitting batch'),
        no_labels_retried=True,explanation='The frozen reader output remains in all primary comparisons. '
        'Only batches with no judge reply returned were divided before generation. The comparison below '
        'drops the same affected IDs from every arm solely to check sensitivity to answer length.')
    if matched:
        reduced={k:[r for r in group if r['idx'] not in matched] for k,group in cases.items()}
        anomalies['sensitivity_without_truncations']={k:compare(rs,reduced['static']) for k,rs in reduced.items()}
    total={k:sum(costs[case][m][k] for case in costs for m in ('reader','judge'))
           for k in ('requests','input_tokens','output_tokens')}
    report=dict(status='complete, descriptive context check on the already studied Friends sample',
            recorded=costs['temporal']['completed'],plans=plans,table=table,costs=costs,
            measured_total=total,anomalies=anomalies,
            extra_comparison=compare(cases['related'],cases['random']),
            base=digest(previous.DEST),api_calls=0,api_yuan=0,build_calls=0,
            reused='Same prior BF16 source and query vectors, fixed static contexts and saved answers.',
            limitations=['First local cost aggregation overwrote usage keys with model metadata. Keys separated '
                         'before saving the summary. The answers and judgments were unchanged.',
                         'Post-hoc paired ablation. All 61 test rows from the existing split. No training or feedback to the model. '
                         'Results are on this one 4B/27B setup. Related adds the nearest logged training prompt and first '
                         'model reply, regardless of correctness. Random is uniform, not guaranteed unrelated.',
                         'Simulated dates may repeat and a reference can be expressed using different words. Visible literal '
                         'is only an exploratory substring count. One temporal condition was added separately after checking '
                         'dates in the question bodies. No reference answers were used to select context.',
                         'Initial waiting judge shell was replaced before grading to share one 27B load. Never retried for wrong '
                         'answers, refusal, truncation or parsing. Invalid judges count as wrong. No compute rental cost included.'],
            script=digest(Path(__file__)),artifacts={p.relative_to(ROOT).as_posix():digest(p) for p in sources})
    previous.save(STUDY,(json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode())
    for k,v in table.items():
        print(k,round(v['mean_tokens'],1),v['date_match'],v['visible_references'],v['output_limit'],
              *[(v[c]['correct'],v[c]['win'],v[c]['loss'],v[c]['seen']['correct'],v[c]['novel']['correct'])
                for c in ('official','strict')])
    print(digest(STUDY))


if __name__=='__main__':
    run()
