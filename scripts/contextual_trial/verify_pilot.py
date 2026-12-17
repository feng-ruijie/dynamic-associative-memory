"""Frozen Friends replay. Never use this comparison for selecting ranking parameters."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
from datetime import datetime
import json,csv,io
from .common import read,digest,now,question,render,prompt
from . import prepare,grade,raw_index,develop
from scripts.friends_bench import infer,report as previous

OUT=prepare.OUT
ROOT=prepare.ROOT
EXP=ROOT/'benchmarks/reproduction/experiments'


def receipts(path):
    rows=infer.lines(path)
    responses=[r for b in rows for r in b['rows']]
    return dict(batches=len(rows),requests=len(responses),seconds=sum(b['seconds'] for b in rows),
          input_tokens=sum(r['input_tokens'] for r in responses),output_tokens=sum(r['output_tokens'] for r in responses),
          max_input=max((r['input_tokens'] for r in responses),default=0),
          max_output=max((r['output_tokens'] for r in responses),default=0),
          finish=dict(Counter(r['finish'] for r in responses)))


def verify_case(root,case,ns):
    d=root/case
    for f in ('sealed.json','answered.json','graded.json'):
        assert all(digest(d/p)==v for p,v in read(d/f)['hashes'].items()),f
    graded=read(d/'graded.json')
    assert graded['model']['dtype']=='torch.bfloat16' and graded['model']['model']=='Qwen3.8-27B'
    assert read(d/'answered.json')['model']['model']=='Qwen3.5-4B'
    assert read(d/'sealed.json')['time'] < read(d/'answered.json')['time'] < read(d/'grade-lock.json')['time']
    work=read(d/'pending.json')
    generated={r['key']:r for b in infer.lines(d/'answers.jsonl') for r in b['rows']}
    assert len(generated)==len(work)
    old=read(d/'reused.json')
    assert generated.keys().isdisjoint(old)
    all_answers=read(d/'complete.json')
    assert all_answers==generated|old
    if old and case=='switches':
        earlier={r['key']:r for b in infer.lines(previous.OUT/'answers.jsonl') for r in b['rows']}
        assert all(earlier[k]==r for k,r in old.items())
    req=read(d/'requests.json')
    assert len(req)==len(all_answers)
    for r in req:
        actual=all_answers[r['key']]
        assert actual['messages']==r['messages'] and actual['padded_input']+actual['limit']<=16000
    queue,cached,mapping=grade.tasks(root,case,ns)
    new={r['key']:r for b in infer.lines(d/'judge27.jsonl') for r in b['rows']}
    assert len(new)==len(queue)
    for r in queue:
        result=new[r['key']]
        assert r['messages']==result['messages'] and result['padded_input']+result['limit']<=16000
    allocated=new|cached
    labels={k:{m:True if v=='exact' else infer.parse(allocated[v]['text']) for m,v in row.items()}
            for k,row in mapping.items()}
    assert labels==read(d/'verdict.json')
    return all_answers,labels,dict(reader=receipts(d/'answers.jsonl'),judge=receipts(d/'judge27.jsonl'),
                 reused_reader=len(old),reused_judge=len(cached),completed=graded['finished'])


def run():
    d=OUT/'switches'
    train,test=prepare.inputs('friends')
    assert len(train)==239 and len(test)==61
    original=read(previous.OUT/'retrieval.json')
    turns=raw_index.get_turns(OUT,'friends')
    docs={m:develop.norm(t['speaker']+' '+t['text']) for m,t in turns.items()}
    ref=read(previous.OUT/'grade-input.json')['refs']
    rows=read(d/'retrieval.json')
    plan=read(d/'plan.json')
    assert all(digest(OUT/p)==h for p,h in plan['hashes'].items())
    assert plan['dev']==digest(OUT/'dev_switches.json')
    answers,verdicts,cost=verify_case(OUT,'switches','friends')
    diag=Counter()
    cases=[]
    for row,q,prior in zip(rows,test,original,strict=True):
        idx=q['test_idx']
        assert row['id']==prior['id']==idx
        base=row['arms']['static']
        assert prior['arms']['239']['static']['key']==base['key']
        assert prior['arms']['239']['usage']['key']==row['arms']['original']['key']
        target=develop.norm(ref[str(idx)])
        missed=not any(develop.contains(target,docs[m]) for m in base['selected'])
        seeds=set(row['seeds'])
        if missed:
            diag['missing_literal']+=1
            shown=[e['logs']['embedder']['shown'] for e in train]
            possible={m for nodes in shown for m in nodes if develop.contains(target,docs[m])}
            diag['in_support']+=int(bool(possible))
            diag['paired_with_seed']+=int(any((set(g)-{m}) & seeds for g in shown for m in g if m in possible))
        for m,a in row['arms'].items():
            text='\n'.join(render(turns[k]) for k in a['selected'])
            ans=answers[a['key']]
            assert ans['messages']==prompt(text,q['input_prompt'])
            cases.append(dict(id=idx,method=m,question=q['input_prompt'],reference=ref[str(idx)],
                 selected=a['selected'],tokens=a['tokens'],history_targets=sorted(row['cold']),bonus=a['extra'],
                 changed_set=set(a['selected'])!=set(base['selected']),changed_input=base['key']!=a['key'],
                 response=ans['text'],official=verdicts[a['key']]['official'],strict=verdicts[a['key']]['strict'],
                 key=a['key']))
    table={}
    for variant in plan['arms']:
        part=[r for r in cases if r['method']==variant]
        comparisons={}
        for method in ('official','strict'):
            ds=[bool(r[method])-bool(verdicts[row['arms']['static']['key']][method]) for r,row in zip(part,rows,strict=True)]
            comparisons[method]=dict(correct=sum(r[method] is True for r in part),invalid=sum(r[method] is None for r in part),
                                     win=ds.count(1),loss=ds.count(-1))
        table[variant]=dict(n=len(part),**comparisons,changed_set=sum(r['changed_set'] for r in part),
                    changed_input=sum(r['changed_input'] for r in part),tokens=sum(r['tokens'] for r in part))
    output=d/'review.csv'
    previous.save(output,previous.csv_bytes(cases))
    common={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(d.iterdir()) if p.is_file()}
    for path in ('switch-complete.tar.xz','input.tar.xz','dev1.json','dev2.json','dev3.json','dev_switches.json',
                 'friends.train.json','friends.test.json','friends.similarity.npy','friends.train.rank.json',
                 'friends.build.json','friends.reply.json','pilot.log','pilot.exit','pilot2.log','pilot2.exit',
                 'switch_answer.log','switch_answer.exit','switch_judge.log','switch_judge.exit','tests-v1.log'):
        p=OUT/path
        common[p.relative_to(ROOT).as_posix()]=digest(p)
    result=dict(recorded=cost['completed'],status='Complete Friends regression, no lift. Separate from validation.',
            plan=plan,methods=table,training=read(OUT/'dev_switches.json')['table'],
            coverage_diagnostic=diag,triggered=sum(bool(x['cold']) for x in rows),
            difference_with_extra_recall=sum(r['arms']['margin']['key']!=r['arms']['both']['key'] for r in rows),
            diagnostic='Post-hoc exact reference substring after normalization in speaker+text. No semantic guarantee.',
            inference=cost,api_cost_cny=0,reference_run=previous.DEST.relative_to(ROOT).as_posix(),
            reference_summary=digest(previous.DEST),retrieval_seconds=read(d/'sealed.json')['seconds'],
            building=read(OUT/'friends.build.json'),extra_dev_embedding=read(OUT/'friends.reply.json'),
            limitations=['Repeated prompts retained. Historical, already examined test set, same logged Embed-M policy. '
                         '4B greedy BF16 reader with frozen original answers for identical inputs. 27B original and strict '
                         'judge prompts. No label feedback to the ranker. No new hidden validation scores.',
                         'First pilot import failed due to an older module on the server. Fixed before retrieving. '
                         'Gateway ended twice, reconnected with keepalive and checked receipts. No replay of model outputs. '
                         'First local diagnostic expected a set in place of a list and was corrected before counting.',
                         'Training-only explorations of additional windows, response nodes and alternative feedback '
                         'do not enter these five arms. Parameter selection was by a training-fold text proxy.'],
            artifacts=common)
    dest=EXP/'friends-activation-margin-20261214.json'
    previous.save(dest,(json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode())
    print(table,diag,cost,digest(dest))


if __name__=='__main__':
    run()
