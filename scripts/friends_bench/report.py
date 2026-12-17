"""Offline scoring, exposure diagnostics and receipt audit for the Friends full replay."""
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from math import comb
from pathlib import Path
from statistics import mean
import csv
import io
import json

from . import build, prepare, infer, verify

ROOT=prepare.ROOT
OUT=prepare.OUT
DEST=ROOT/'benchmarks/reproduction/experiments'/(OUT.name+'.json')


def receipts(name,jobs,limit):
    batches=infer.lines(OUT/(name+'.jsonl'))
    prompts={r['key']:r['messages'] for r in jobs}
    observed={}
    for batch in batches:
        for r in batch['rows']:
            k=r['key']
            assert k not in observed and r['messages']==prompts[k]
            assert r['input_tokens']<=r['padded_input'] and r['padded_input']+limit<=16000
            assert r['limit']==limit and 0<r['output_tokens']<=limit
            assert (r['finish']=='eos')==(r['stop_id'] is not None)
            if name.startswith('audit-'):
                r['label']=infer.parse(r['text'])
            if name=='judge':
                assert infer.parse(r['text'])==r['label']
            observed[k]=r
    assert len(jobs)==len(observed) and prompts.keys()==observed.keys()
    rows=list(observed.values())
    usage=dict(calls=len(rows),batches=len(batches),seconds=sum(b['seconds'] for b in batches),
               finish=dict(Counter(r['finish'] for r in rows)),limit=limit,
               max_input=max((r['input_tokens'] for r in rows),default=0),
               max_output=max((r['output_tokens'] for r in rows),default=0),
               max_padded=max((r['padded_input'] for r in rows),default=0),
               input_tokens=sum(r['input_tokens'] for r in rows),output_tokens=sum(r['output_tokens'] for r in rows))
    return observed,usage


def check():
    spec,train,test=build.inputs(OUT)
    assert (train,test)==prepare.get_rows() and (OUT/'infer.exit').read_text().strip()=='0'
    rendered=build.read(OUT/'turns.json')
    replay={r['id']:r for r in train}
    for item in prepare.open_rows('train',['test_idx','dialog_embedder']):
        first=json.loads(item['dialog_embedder'])[0]['content']
        assert all(build.render(rendered[m]) in first for m in replay[item['test_idx']]['shown'])
    for mark in ('build.json','retrieval-sealed.json','done.json'):
        verify.check_hashes(mark)
    for name in ('infer.py','build.py','retrieve.py'):
        assert build.digest(OUT/name)==build.digest(Path(__file__).with_name(name))
    lock=build.read(OUT/'inference-lock.json')
    done=build.read(OUT/'done.json')
    seal=build.read(OUT/'answers-sealed.json')
    validation=build.read(OUT/'verified.json')
    assert validation['verifier']==build.digest(Path(verify.__file__))
    assert validation['hash']==lock['sealed']==build.digest(OUT/'retrieval-sealed.json')
    assert lock['reader']==build.digest(OUT/'infer.py') and lock['backend']==build.digest(OUT/'usage_bf16_build.py')
    assert seal['lock']==build.digest(OUT/'inference-lock.json')
    assert seal['answers']==build.digest(OUT/'answers.jsonl')
    assert build.read(OUT/'retrieval-sealed.json')['time']<lock['time']<seal['time']<done['time']
    assert done['model']['dtype']=='torch.bfloat16' and done['model']['api_calls']==0
    assert done['model']['model']=='Qwen3.5-4B' and done['model']['greedy'] and not done['model']['thinking']
    assert seal['model']==done['model']
    prepare.grading()  # Existing file must exactly match the pinned grader and raw labels.
    answers,acost=receipts('answers',build.read(OUT/'requests.json'),spec['config']['answer_output_limit'])
    grade_jobs,mapping=infer.grade_tasks(OUT)
    assert len(answers)==validation['requests']==seal['jobs']
    assert len(grade_jobs)==done['judge_jobs'] and mapping==build.read(OUT/'grade-map.json')
    judges,jcost=receipts('judge',grade_jobs,spec['config']['judge_output_limit'])
    jcost.update(unparsed=sum(j['label'] is None for j in judges.values()),
                 bypass_exact=sum(k=='exact' for k in mapping.values()))
    assert infer.lines(OUT/'answers.jsonl')[-1]['time']<=seal['time']
    if judges:
        assert infer.lines(OUT/'judge.jsonl')[0]['time']>seal['time']
    return spec,train,test,answers,judges,mapping,dict(reader=acost,judge=jcost)


def annotate(train,test,answers,judges,mapping):
    body_counts=Counter(prepare.qbody(r['question']) for r in train)
    testcounts=Counter(prepare.qbody(r['input_prompt']) for r in test)
    refs=build.read(OUT/'grade-input.json')['refs']
    rows=[]
    for q,r in zip(test,build.read(OUT/'retrieval.json'),strict=True):
        i=q['test_idx']
        assert i==r['id']
        body=prepare.qbody(q['input_prompt'])
        base=r['arms']['0']['static']
        first=answers[base['key']]['text']
        for step,group in r['arms'].items():
            for method,x in group.items():
                a=answers[x['key']]
                jk=mapping[x['key']]
                j=judges.get(jk)
                assert (jk=='exact')==infer.exact(a['text'],refs[str(i)])
                if jk!='exact':
                    assert j is not None
                label='exact' if j is None else ('invalid' if j['label'] is None else ('correct' if j['label'] else 'wrong'))
                rows.append(dict(test_idx=i,step=int(step),arm=method,body_seen=bool(body_counts[body]),
                         train_times=body_counts[body],test_times=testcounts[body],question=body,
                         prompt=q['input_prompt'],selected=x['selected'],tokens=x['tokens'],request=x['key'],
                         changed_context=x['key']!=base['key'],changed_set=set(x['selected'])!=set(base['selected']),
                         response=a['text'],answer_changed=a['text']!=first,reference=refs[str(i)],
                         verdict=label,correct=int(label in ('correct','exact')),judge_key=jk,
                         input_tokens=a['input_tokens'],output_tokens=a['output_tokens'],finish=a['finish']))
    return rows


def compare(rows,other):
    assert [x['test_idx'] for x in rows]==[y['test_idx'] for y in other]
    diffs=[a['correct']-b['correct'] for a,b in zip(rows,other)]
    win=diffs.count(1)
    loss=diffs.count(-1)
    n=win+loss
    # Descriptive paired test only. Dates and topics overlap within one dialogue.
    p=min(1.,2*sum(comb(n,i) for i in range(min(win,loss)+1))/2**n)
    return dict(wins=win,losses=loss,unchanged=len(rows)-n,points=100*mean(diffs),
                paired_binomial_two_sided=p)


def summarize(rows,static):
    def part(group):
        correct=sum(r['correct'] for r in group)
        return dict(n=len(group),correct=correct,accuracy=100*correct/len(group))
    group_means=defaultdict(list)
    for r in rows:
        group_means[r['question']].append(r['correct'])
    return dict(**part(rows),seen=part([r for r in rows if r['body_seen']]),
                novel=part([r for r in rows if not r['body_seen']]),
                equal_question_body_pct=100*mean(mean(x) for x in group_means.values()),
                exact=sum(r['verdict']=='exact' for r in rows),invalid=sum(r['verdict']=='invalid' for r in rows),
                changed_prompts=sum(r['changed_context'] for r in rows),
                changed_membership=sum(r['changed_set'] for r in rows),
                changed_responses=sum(r['answer_changed'] for r in rows),
                mean_evidence_tokens=mean(r['tokens'] for r in rows),max_evidence_tokens=max(r['tokens'] for r in rows),
                reader_input_tokens=sum(r['input_tokens'] for r in rows),
                reader_output_tokens=sum(r['output_tokens'] for r in rows),
                vs_static=compare(rows,static))


def dynamics(history,state):
    freq=defaultdict(set)
    for row in history:
        for pair in combinations(sorted(row['shown']),2):
            freq[pair].add(prepare.qbody(row['question']))
    counts=Counter(e['coactivation_count'] for e in state['usage'])
    assert len(freq)==len(state['usage']) and sum(k*n for k,n in counts.items())==10*len(history)
    return dict(edges=len(freq),repeated=sum(n for k,n in counts.items() if k>1),
                multiple_question_bodies=sum(len(s)>1 for s in freq.values()),
                activation_histogram={str(k):n for k,n in counts.items()},
                max_weight=max((e['weight'] for e in state['usage']),default=0.),
                mean_weight=mean(e['weight'] for e in state['usage']) if freq else 0.,
                positive_steps=state['positive_steps'],positive_edges=len(state['positive']),shuffle=state['shuffle'])


def propagation(rows,step):
    result={}
    for name in ('usage','shuffled','frequency','positive'):
        q=[r['arms'][str(step)][name] for r in rows]
        ref=[r['arms']['0']['static'] for r in rows]
        result[name]=dict(queries_with_boost=sum(bool(x['boosts']) for x in q),
            queries_with_boosted_selection=sum(bool(set(x['selected'])&x['boosts'].keys()) for x in q),
            same_set_new_order=sum(x['key']!=y['key'] and set(x['selected'])==set(y['selected'])
                                   for x,y in zip(q,ref,strict=True)),
            new_records=sum(len(set(x['selected'])-set(y['selected'])) for x,y in zip(q,ref,strict=True)))
    return result


def calibration(grades,mode):
    stats={}
    for kind in ('match','abstain','unrelated'):
        controls=[row for key,row in grades.items() if key.startswith(mode+'/'+kind+':')]
        assert len(controls)==16
        stats[kind]=dict(n=len(controls),correct_decision=sum(x['label']==(kind=='match') for x in controls),
                         called_correct=sum(x['label'] is True for x in controls),
                         unparsed=sum(x['label'] is None for x in controls))
    return stats


def audit_scores(rows,judges):
    from . import audit_judge
    assert build.digest(OUT/'audit_judge.py')==build.digest(Path(audit_judge.__file__))
    assert (OUT/'27b.exit').read_text().strip()=='0'
    hashes=(OUT/'27b.sha256').read_text().splitlines()
    checks=(OUT/'27b.log').read_text().splitlines()
    assert len(hashes)==len(checks)==18
    assert all(line==record.split(maxsplit=1)[1]+': OK' for line,record in zip(checks,hashes,strict=True))
    encoded=build.read(OUT/'answers-sealed.json')
    assert build.digest(OUT/'answers.jsonl')==encoded['answers']
    audits={}
    for size in ('4b','27b'):
        stem='audit-'+size
        assert (OUT/(stem+'.exit')).read_text().strip()=='0'
        meta=build.read(OUT/(stem+'-done.json'))
        plan=build.read(OUT/(stem+'-plan.json'))
        assert meta['plan']==build.digest(OUT/(stem+'-plan.json'))
        assert plan['code']==build.digest(OUT/'audit_judge.py') and plan['done']==build.digest(OUT/'done.json')
        assert meta['hash']==build.digest(OUT/(stem+'.jsonl'))
        assert meta['model']['model']==('Qwen3.5-4B' if size=='4b' else 'Qwen3.8-27B')
        assert meta['model']['dtype']=='torch.bfloat16' and meta['model']['model_api_calls']==0
        jobs=audit_judge.prepare(OUT,size=='27b')
        grades,cost=receipts(stem,jobs,1024)
        assert len(grades)==plan['n']
        audits[size]=dict(plan=plan,complete=meta,compute=cost,official=calibration(grades,'official'))
    audits['27b']['strict']=calibration(grades,'strict')
    counts={}
    for rubric in ('official','strict'):
        ballots={k.split('/',1)[1]:v for k,v in grades.items() if k.startswith(rubric+'/')
                 and k.split('/',1)[1] in judges}
        assert ballots.keys()==judges.keys()
        counts[rubric]=dict(n=len(ballots),correct=sum(x['label'] is True for x in ballots.values()),
                     invalid=sum(x['label'] is None for x in ballots.values()),
                     disagree_with_reader=sum(v['label']!=judges[k]['label'] for k,v in ballots.items()))
        for row in rows:
            verdict=row['judge_key']
            label=True if verdict=='exact' else ballots[verdict]['label']
            row['audit_'+rubric]=int(label is True)
            row['audit_'+rubric+'_label']='invalid' if label is None else ('correct' if label else 'wrong')
    audits['unique_candidate_checks']=counts
    return audits


def csv_bytes(rows):
    def clean(v):
        if isinstance(v,list):
            return ' '.join(v)
        if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')):
            return "'"+v
        return v
    sink=io.StringIO(newline='')
    writer=csv.DictWriter(sink,fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({k:clean(v) for k,v in row.items()})
    return sink.getvalue().encode('utf-8-sig')


def save(file,content):
    if file.exists():
        assert file.read_bytes()==content,file
    else:
        with file.open('xb') as stream:
            stream.write(content)


def report():
    spec,train,test,answers,judges,mapping,usage=check()
    all_rows=annotate(train,test,answers,judges,mapping)
    audits=audit_scores(all_rows,judges)
    traces=build.read(OUT/'retrieval.json')
    verified=build.read(OUT/'verified.json')
    assert len(all_rows)==verified['selections']
    states=build.read(OUT/'snapshots.json')
    bygroup=defaultdict(list)
    for row in all_rows:
        bygroup[row['step'],row['arm']].append(row)
    static=bygroup[0,'static']
    table={}
    curve=[]
    for step in spec['snapshots']:
        summary={}
        for method in spec['arms']:
            group=bygroup[step,method]
            assert len(group)==61
            v=summarize(group,static)
            summary[method]=v
            curve.append(dict(step=step,arm=method,correct=v['correct'],total=v['n'],accuracy=v['accuracy'],
                       seen_correct=v['seen']['correct'],seen_n=v['seen']['n'],
                       new_correct=v['novel']['correct'],new_n=v['novel']['n'],
                       mean_evidence_tokens=v['mean_evidence_tokens'],changed_input=v['changed_prompts'],
                       changed_sources=v['changed_membership'],wins=v['vs_static']['wins'],
                       losses=v['vs_static']['losses']))
        assert summary['static']['changed_prompts']==0
        if step==0:
            assert all(v==summary['static'] for v in summary.values())
        table[str(step)]=dict(methods=summary,edges=dynamics(train[:step],states[str(step)]),
                propagation=propagation(traces,step),
                usage_vs_shuffled=compare(bygroup[step,'usage'],bygroup[step,'shuffled']),
                usage_vs_frequency=compare(bygroup[step,'usage'],bygroup[step,'frequency']))
    assert all(table[str(k)]['methods']['static']==table['0']['methods']['static'] for k in spec['snapshots'])
    for rubric in ('official','strict'):
        field='audit_'+rubric
        def graded(group):
            return [dict(r,correct=r[field],verdict=r[field+'_label']) for r in group]
        for step in spec['snapshots']:
            metrics={m:summarize(graded(bygroup[step,m]),graded(static)) for m in spec['arms']}
            table[str(step)][field]=metrics
            for row in curve:
                if row['step']==step:
                    z=metrics[row['arm']]
                    row.update({field+'_correct':z['correct'],field+'_accuracy':z['accuracy'],
                        field+'_wins':z['vs_static']['wins'],field+'_losses':z['vs_static']['losses'],
                        field+'_seen_correct':z['seen']['correct'],field+'_novel_correct':z['novel']['correct']})
        print('27B post-hoc check',rubric,'at step 239, correct out of 61',
              {m:table['239'][field][m]['correct'] for m in spec['arms']})
    print('Original 4B judge failed abstention controls. Original judgments retained for audit.')
    save(OUT/'final-61.csv',csv_bytes([r for r in all_rows if r['step']==239]))
    save(OUT/'review.csv',csv_bytes(all_rows))
    save(OUT/'curve.csv',csv_bytes(curve))
    save(OUT/'changes.csv',csv_bytes([r for r in all_rows if r['changed_context']]))
    done=build.read(OUT/'done.json')
    enc=build.read(OUT/'build.json')
    retrieval=build.read(OUT/'retrieval-sealed.json')
    reader=build.read(OUT/'answers-sealed.json')
    stamp=datetime.fromisoformat
    phases=dict(build=enc['seconds'],retrieval=retrieval['seconds'],edge_computation=retrieval['edge_seconds'],
                load_model=reader['model']['load_seconds'],reader_including_load=reader['seconds'],
                judge=done['judge_seconds'],inference_including_wait=done['seconds'],
                wall_clock=(stamp(done['time'])-stamp((OUT/'build.log').read_text(encoding='utf8').splitlines()[0])).total_seconds())
    lang_in=sum(v['input_tokens'] for v in usage.values())
    lang_out=sum(v['output_tokens'] for v in usage.values())
    inputs=[OUT/'base.tar',OUT/'final.tar.xz',OUT/'audit.tar.xz']
    assert all(p.is_file() for p in inputs)
    if not DEST.exists() and not (OUT/'learning.png').exists():
        from .figure import draw
        draw(table,OUT/'learning.png',audits)
    files=sorted(p for p in OUT.iterdir() if p.is_file())
    source=sorted(Path(__file__).resolve().parent.glob('*.py'))+[ROOT/'tests/test_friends_bench.py',
             ROOT/'associative_memory/cocitation.py',ROOT/'associative_memory/usage_study.py',
             ROOT/'associative_memory/evidence.py',ROOT/'associative_memory/budget.py',ROOT/'scripts/usage_bf16_build.py']
    summary=dict(status='complete, original 4B self-judgment unreliable',recorded=audits['27b']['complete']['time'],
        original_end=done['time'],protocol=spec,verified=verified,stages=table,posthoc_judge_audit=audits,
        cost_including_audit=dict(input_tokens=lang_in+sum(audits[k]['compute']['input_tokens'] for k in ('4b','27b')),
               output_tokens=lang_out+sum(audits[k]['compute']['output_tokens'] for k in ('4b','27b')),
               embedding_tokens=enc['input_tokens']),
        embedding_build=enc, retrieval=retrieval,reader=reader,finish=done,timings_seconds=phases,
        workload=usage,model_input=lang_in,model_output=lang_out,new_api_calls=0,new_api_yuan=0,
        scoring=dict(official_scorer=build.read(OUT/'grade-input.json')['scorer'],
                     interpretation='All 61 test IDs scored once per checkpoint per method. Exact case-insensitive '
                     'match after strip or extra final period, otherwise blind original DialSim rubric. Local 4B greedy '
                     'self-judge, same model as reader. No resampling. Invalid labels count as wrong. '
                     'Seen and novel compare exact question bodies without the external time preamble. '
                     'Paired tests descriptive only, one shared corpus and repeated question dates.'),
        limitations=['4B accepted 176 of 180 candidates including explicit refusals. Original scores are archived '
                     'for provenance only. The 27B comparison is a post-hoc diagnostic with frozen reader outputs. '
                     'Official mode uses the original full question. Strict mode also changes prompt scope to the '
                     'question body. Neither is an independent human assessment.',
                     'Official split without filtering. Custom frozen-corpus hybrid and dynamic graph, not an '
                     'official leaderboard run. No per-test labels, historical answers, or test feedback in retrieval. '
                     'The corpus is fully visible, including turns later than some simulated question dates.',
                     'Learning uses the first five turns shown by the published Embed-M logging policy. These were '
                     'not selected by our model. The positive subset uses simulated score 9, not human supervision.',
                     'Static refers to fixed hybrid search with within-session adjacency. No generated note graph. '
                     'Five turns per prompt under a 2000-token cap. The query embedding uses only the question body; '
                     'the reader sees the date and complete prompt. Different conditions may share a response only '
                     'for identical model inputs under the same test ID. Tokens exclude padding and include end tokens.',
                     'The positive-history and frequency-only control are secondary. Only 500 shuffle attempts '
                     'per checkpoint, so original edges can remain. Do not pool checkpoints as independent tests.',
                     'A first input transfer failed before model loading. The complete input was re-transferred, '
                     'and local archive unpacking path errors were fixed before checksum verification. No model retry. '
                     'Session 203 has a whitespace-only separator; parser accepts it and '
                     'preserves all session numbers. Non-speech lines without a speaker colon are archived. '
                     'No rented-compute cost estimate or historical logging-model cost included.'],
        source_code={p.relative_to(ROOT).as_posix():build.digest(p) for p in source},
        artifacts={p.relative_to(ROOT).as_posix():build.digest(p) for p in files})
    save(DEST,(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
    print('tokens',lang_in,lang_out,usage)
    print('sha256',build.digest(DEST))


if __name__=='__main__':
    report()
