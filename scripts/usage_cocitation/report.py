"""Verify the locked traces before joining the held-out labels. No model calls."""
from collections import Counter,defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter
import csv
import json
import sqlite3
from contextlib import closing
import numpy as np

from associative_memory.budget import count_tokens,tokenizer_fingerprint
from associative_memory.config import Config
from associative_memory.cocitation import CitationEvent,usage_edges
from associative_memory.usage_study import rewired
from scripts.locomo_ds96.report import rescore
from .pilot import message,parse
from .split import ROOT,BASE,SOURCE,digest,read,norm,pair
from .trial import ARMS,ANSWER_ARMS,STEPS,SEED,train_trace

OUT=ROOT/'runs/locomo-cocitation-4b-20261213'
EXP=ROOT/'benchmarks/reproduction/experiments'


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def jlines(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]


def write_csv(answered):
    with (OUT/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(answered[0]))
        writer.writeheader()
        for row in answered:
            writer.writerow({k:("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@')) else v)
                             for k,v in row.items()})


def check_outputs(prefix, requests):
    info=read(OUT/(prefix+'-model.json'))
    batches=jlines(OUT/(prefix+'-outputs.jsonl'))
    results={}
    unique={(r['ns'],r['index'],r['context_hash']):r for r in requests}
    for b in batches:
        for row in b['rows']:
            key=tuple(row['key'])
            req=unique[key]
            assert key not in results and row['messages']==message(req)
            assert row['padded_input']+row['limit']<=16000 and row['input_tokens']<=row['padded_input']
            assert row['output_tokens']<=row['limit'] and row['limit']==info['limit']
            assert all(row[k]==v for k,v in parse(row,req['source_ids']).items())
            results[key]=row
    assert len(results)==info['unique']==len(unique) and len(requests)==info['logical']
    assert info['model']=='Qwen3.5-4B' and info['api_calls']==0 and info['dtype']=='torch.bfloat16'
    return results,workload(batches,info)


def workload(batches,model):
    rows=[r for b in batches for r in b['rows']]
    return dict(model=model,batches=len(batches),calls=len(rows),seconds=sum(b['seconds'] for b in batches),
                input_tokens=sum(r['input_tokens'] for r in rows),output_tokens=sum(r['output_tokens'] for r in rows),
                max_input=max(r['input_tokens'] for r in rows),max_output=max(r['output_tokens'] for r in rows),
                finish=dict(Counter(r['finish'] for r in rows)),statuses=dict(Counter(
                    r['status'] if 'status' in r else r['label'] or 'unparsed' for r in rows)))


def audit_split():
    """Independently recompute all three exclusion criteria on the *actual* final sets."""
    enc={}
    for f in [OUT/'candidate_queries.npz',*sorted((BASE/'project').glob('*/queries.npz'))]:
        with np.load(f,allow_pickle=False) as z:
            enc.update(zip(z['texts'].tolist(),z['vectors'],strict=True))
    prefix='Instruct: Given a question, retrieve passages that contain evidence to answer it.\nQuery: '
    def items(group):
        return [q for seq in group.values() for q in seq]
    s=items(read(OUT/'training-plan.json')['training'])
    d=items(read(OUT/'dev.json'))
    t=read(OUT/'test.json')
    audit={}
    for name,a,b in [('support_test',s,t),('dev_test',d,t),('support_dev',s,d)]:
        matrix_a,matrix_b=[np.stack([enc[prefix+q['question']] for q in group]) for group in (a,b)]
        cosines=matrix_a@matrix_b.T
        normalized_a,normalized_b=[[norm(q['question']) for q in group] for group in (a,b)]
        lexical=[pair(l,r) for l in normalized_a for r in normalized_b]
        scores=[float(np.max(cosines)),max(v[0] for v in lexical),max(v[1] for v in lexical)]
        assert all(v<th for v,th in zip(scores,read(OUT/'split.json')['thresholds'],strict=True))
        assert not set(normalized_a)&set(normalized_b)
        assert not ({(r['ns'],r['index']) for r in a}&{(r['ns'],r['index']) for r in b})
        audit[name]=dict(left=len(a),right=len(b),pairs=len(a)*len(b),identical_ids=0,
                         identical_normalized=0,max_cosine=scores[0],max_jaccard=scores[1],max_sequence=scores[2])
    return audit


def verify():
    protocol=read(OUT/'protocol.json')
    registered=read(OUT/'registered.json')
    split=read(OUT/'split.json')
    frozen=read(OUT/'sealed.json')
    lock=read(OUT/'lock.json')
    assert registered['protocol']==digest(OUT/'protocol.json') and registered['time']<lock['time']<frozen['time']
    assert digest(OUT/'lock.json')==frozen['lock'] and digest(OUT/'retrieval.json')==frozen['retrieval']
    assert digest(OUT/'test-inputs.json')==frozen['test_inputs'] and digest(SOURCE)==split['dataset']
    assert digest(OUT/'split.json')==protocol['split'] and digest(OUT/'training-plan.json')==protocol['training_plan']
    assert digest(OUT/'test.json')==protocol['blocked'] and digest(OUT/'split.py')==split['code']
    assert all(digest(OUT/k)==v for obj in (lock['hashes'],protocol['code'],split['hashes']) for k,v in obj.items())
    assert all(digest(path)==digest(OUT/path.name) for path in
               [ROOT/'associative_memory/cocitation.py',*(Path(__file__).parent/n for n in
                ('trial.py','split.py','pilot.py','grade.py'))])
    assert all((OUT/(k+'.exit')).read_text().strip()=='0' for k in ['split2','train','develop','retrieve','answer','grade'])
    training=read(OUT/'training-plan.json')
    test=read(OUT/'test.json')
    dev=read(OUT/'dev.json')
    support=training['training']
    histories=train_trace(OUT)
    support_rows=read(OUT/'support-inputs.json')
    _,support_usage=check_outputs('support',support_rows)
    history=read(OUT/'history.json')
    screen={(r['ns'],r['index']):r for r in read(OUT/'screen.json')}
    embargo=read(BASE/'cohort.json')['cohorts']
    held=read(BASE/'protocol.json')['cohort']
    dataset={s['sample_id']:s['qa'] for s in read(SOURCE)}
    labels={(q['ns'],q['index']):q['question'] for q in test}
    assert set(labels)=={(ns,i) for ns,g in held.items() for i in g['indices']}
    assert all(dataset[n][i]['question']==q for (n,i),q in labels.items())
    by_source={}
    checks={}
    for ns,events in histories.items():
        assert [x['id'] for x in events]==[q['index'] for q in support[ns]]
        for q in support[ns]+dev[ns]:
            assert q['index'] not in embargo[ns]['indices'] and dataset[ns][q['index']]['question']==q['question']
            scanned=screen[ns,q['index']]
            assert not scanned['excluded'] and all(scanned[k]<cut for k,cut in
                      zip(('cosine','jaccard','sequence'),split['thresholds'],strict=True))
        original=BASE/'project'/ns
        p=original/'graph.sqlite'
        assert digest(p)==training['graphs'][ns]==read(original/'build.json')['sha256']
        with closing(sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)) as db:
            ids=dict(db.execute('SELECT interaction_id,memory_id FROM node_sources WHERE namespace_id=?',(ns,)))
        by_source[ns]=ids
        cfg=Config(**read(original/'build.json')['config'])
        h=history[ns]
        ev=[CitationEvent(ns,str(r['id']),r['question'],tuple(r['shown']),tuple(ids[t] for t in r['cited']))
            for r in events]
        assert all(list(a.shown)==b['shown'] and list(a.cited)==b['cited'] and a.query==b['query']
                   for a,b in zip(ev,h['events'],strict=True))
        for method in ('cited','shown','rank_matched'):
            assert usage_edges(ev,cfg,method)==h['edges'][method]
        assert rewired(h['edges']['cited'],SEED,500)[0]==h['edges']['shuffled']
        checks[ns]=dict(support=len(ev),dev=len(dev[ns]),test=len(held[ns]['indices']),config=cfg.to_dict(),
                        graph_sha256=training['graphs'][ns],
                        max_support_to_test_cosine=max(screen[ns,int(e.event_id)]['cosine'] for e in ev),
                        citations=h['citation_sizes'],multi=h['multi_source'],counts={m:len(v) for m,v in h['edges'].items()},
                        rewiring=h['rewiring'],usage_write_seconds=h['seconds'])
    test_rows=read(OUT/'test-inputs.json')
    results,answer_usage=check_outputs('test',test_rows)
    assert len(test_rows)==96*len(ANSWER_ARMS)
    assert {tuple(r['key'])[:2] for r in results.values()}==set(labels)
    judge=read(OUT/'judge-model.json')
    assert judge['model']=='Qwen3.5-4B' and judge['dtype']=='torch.bfloat16' and judge['api_calls']==0
    assert judge['answers']==digest(OUT/'test-outputs.jsonl') and judge['judgments']==digest(OUT/'judge.jsonl')
    rubric=BASE/'judge/rubric.json'
    assert judge['rubric']==digest(rubric)
    messages=read(rubric)['prompt']
    batches=jlines(OUT/'judge.jsonl')
    judges={}
    for b in batches:
        for r in b['rows']:
            ns,i,text=r['key']
            assert r['padded_input']+r['limit']<=16000 and r['input_tokens']<=r['padded_input']
            assert r['output_tokens']<=r['limit']==judge['limit']
            raw=r['text'].removeprefix('```json').removeprefix('```').removesuffix('```').strip()
            try:
                parsed=json.loads(raw)['label']
            except (ValueError,KeyError,TypeError):
                parsed=None
            assert r['label']==(parsed if parsed in ('CORRECT','WRONG') else None)
            assert (ns,i,text) not in judges
            assert r['messages'][0]['content']==messages
            assert json.loads(r['messages'][1]['content'])==dict(question=labels[ns,i],
                         reference=str(dataset[ns][i]['answer']),candidate=text)
            judges[ns,i,text]=r['label']
    assert set(judges)=={(ns,i,r['answer'] or r['text']) for (ns,i,h),r in results.items()}
    assert len(judges)==judge['requests']
    frozen_static={(ns,r['index']):r['retrieval'] for ns in held for r in read(BASE/'project'/ns/'answers.json')}
    queries=read(OUT/'retrieval.json')
    assert len(queries)==len(labels)==96
    assert test_rows==[dict(ns=q['ns'],index=q['index'],question=q['question'],arm=m,**q['arms'][m])
                       for q in queries for m in ANSWER_ARMS]
    th=tokenizer_fingerprint()
    for r in support_rows+test_rows:
        assert r['context_tokens']==count_tokens(r['context'],th)<=2000
        assert r['context_hash']==sha256(r['context'].encode()).hexdigest()
    for q in queries:
        ns,i=q['ns'],q['index']
        f=frozen_static[ns,i]
        assert q['question']==labels[ns,i] and all(f[k]==v for k,v in q['arms']['static'].items())
        assert q['variants']['0']['context']==q['arms']['bare']['context']
        assert set(q['arms'])==set(ARMS) and set(q['variants'])==set(map(str,STEPS))
        for arm in [*q['arms'].values(),*q['variants'].values()]:
            assert arm['context_tokens']==count_tokens(arm['context'],th)<=2000
            assert len(arm['context'].encode())<=16000 and len(arm['selected_ids'])<=40
            assert set(arm['selected_ids'])=={by_source[ns][s] for s in arm['source_ids']}
    return queries,dataset,results,judges,history,checks,dict(support=support_usage,test=answer_usage,
            judge=workload(batches,judge)),by_source


def metrics(rows):
    good=[x for x in rows if x['valid']]
    out=dict(n=len(rows),valid=len(good),recall=100*mean(x['recall'] for x in good),
             complete=sum(x['complete'] for x in good),complete_pct=100*mean(x['complete'] for x in good),
             mean_context=mean(x['tokens'] for x in rows))
    if 'answer' in rows[0]:
        out.update(f1=100*mean(x['f1'] for x in rows),raw_fallback_f1=100*mean(x['fallback_f1'] for x in rows),
             self_judged_correct=sum(x['correct'] for x in rows),
             raw_fallback_correct=sum(x['fallback_correct'] for x in rows),
             unparsed_judges=sum(x['label'] is None for x in rows),
             statuses=dict(Counter(x['status'] for x in rows)),
             input_tokens=sum(x['input_tokens'] for x in rows),output_tokens=sum(x['output_tokens'] for x in rows))
    return out


def contrast(rows,control):
    assert [(x['ns'],x['index']) for x in rows]==[(x['ns'],x['index']) for x in control]
    def delta(k):
        ds=[x[k]-y[k] for x,y in zip(rows,control) if x[k] is not None]
        return dict(points=100*mean(ds),better=sum(d>0 for d in ds),worse=sum(d<0 for d in ds),tied=ds.count(0))
    out=dict(recall=delta('recall'),complete=delta('complete'),
             contexts_changed=sum(x['sources']!=y['sources'] for x,y in zip(rows,control)))
    if 'answer' in rows[0] and 'answer' in control[0]:
        out.update(f1=delta('f1'),correct=delta('correct'),fallback_f1=delta('fallback_f1'),
                   fallback_correct=delta('fallback_correct'))
    return out


def exposure_dev():
    """Score the exploratory follow-up only on the 36 locked development questions."""
    folder=OUT/'dev-exposure'
    plan=read(folder/'plan.json')
    done=read(folder/'done.json')
    assert (folder/'run.exit').read_text().strip()=='0'
    assert done['contexts']==digest(folder/'contexts.json') and done['plan']==digest(folder/'plan.json')
    assert plan['split']==digest(OUT/'dev.json') and plan['lock']==digest(OUT/'lock.json')
    assert plan['gain']==read(OUT/'lock.json')['gain'] and done['api_calls']==0
    assert all(digest(folder/p.name)==plan['code'][p.name]==digest(p) for p in
               (ROOT/'associative_memory/exposure.py',Path(__file__).with_name('exposure_dev.py')))
    dev=read(OUT/'dev-results.json')
    rows=read(folder/'contexts.json')
    keys=lambda r:(r['ns'],r['index'])
    expected={keys(r):r for r in dev['cases']}
    gold={keys(r):set(r['gold']) for r in dev['labels']}
    assert len(rows)==len(expected)==len(gold)==done['queries']==36
    assert {keys(r) for r in rows}==set(expected)==set(gold)
    th=tokenizer_fingerprint()
    results=defaultdict(list)
    for r in rows:
        base=expected[keys(r)]
        assert r['question']==base['question'] and r['arms']['bare']==base['arms']['bare']
        assert r['seeds']==base['seeds'] and list(r['arms'])==plan['methods']
        ids=gold[keys(r)]
        for m,ctx in r['arms'].items():
            assert ctx['context_hash']==sha256(ctx['context'].encode()).hexdigest()
            assert ctx['context_tokens']==count_tokens(ctx['context'],th)<=2000
            assert len(ctx['context'].encode())<=16000 and len(ctx['selected_ids'])<=40
            selected=set(ctx['source_ids'])
            results[m].append(dict(ns=r['ns'],index=r['index'],valid=True,question=r['question'],
                sources=ctx['source_ids'],gold=sorted(ids),tokens=ctx['context_tokens'],
                recall=len(ids&selected)/len(ids),complete=int(ids<=selected)))
    table={m:dict(**metrics(a),vs_bare=contrast(a,results['bare'])) for m,a in results.items()}
    assert table['bare']['recall']==read(OUT/'lock.json')['grid']['bare']['recall']
    return dict(plan=plan,done=done,table=table,
                limitations='Exploratory follow-up after test analysis. Reused development only. '
                'No answer generation, no new test evaluation, no tuning on the 96 questions.'),results


def evaluate():
    start=perf_counter()
    overlap=audit_split()
    queries,dataset,results,judges,history,checks,usage,sid_map=verify()
    arms=defaultdict(list)
    opportunities=[]
    answered=[]
    for q in queries:
        ns,i=q['ns'],q['index']
        gold=dataset[ns][i]
        ids=set(gold.get('evidence',[]))
        valid=bool(ids) and ids<=set(sid_map[ns])
        for name,result in {**q['arms'],**{'step_'+k:v for k,v in q['variants'].items()}}.items():
            selected=set(result['source_ids'])
            row=dict(ns=ns,index=i,arm=name,category=gold['category'],question=q['question'],valid=valid,
                     gold=sorted(ids),sources=result['source_ids'],tokens=result['context_tokens'],
                     recall=len(ids&selected)/len(ids) if valid else None,complete=int(ids<=selected) if valid else None)
            if name in ANSWER_ARMS:
                ans=results[ns,i,result['context_hash']]
                fallback=ans['answer'] or ans['text']
                label=judges[ns,i,fallback]
                row.update(answer=ans['answer'],raw=ans['text'],reference=gold['answer'],label=label,
                           correct=int(bool(ans['answer']) and label=='CORRECT'),
                           fallback_correct=int(label=='CORRECT'),cited=ans['cited'],
                           status=ans['status'],input_tokens=ans['input_tokens'],output_tokens=ans['output_tokens'])
                answered.append(row)
            arms[name].append(row)
        if valid:
            missing=ids-set(q['arms']['bare']['source_ids'])
            events=history[ns]['events']
            shown={n for e in events for n in e['shown']}
            together={n for e in events for n in e['shown'] if (set(e['shown'])-{n})&q['seeds'].keys()}
            candidates={n for e in events for n in e['cited']}
            reachable={n for e in events for n in e['cited'] if (set(e['cited'])-{n})&q['seeds'].keys()}
            assert reachable <= candidates <= shown and reachable <= together <= shown
            miss={sid_map[ns][s] for s in missing}
            opportunities.append(dict(ns=ns,index=i,missing=sorted(missing),
                shown_before=len(miss & shown),shown_with_seed=len(miss & together),gold_count=len(ids),
                cited_before=len(miss & candidates),reachable_by_seed=len(miss & reachable),
                linked_targets=len({v['target'] for v in q['activations'] if v['paired']>0}),
                missing_linked=len(miss & {v['target'] for v in q['activations'] if v['paired']>0})))
    # Only answer scores use reference text. Blank parse failures are kept in the denominator.
    tmp=[dict(candidate=v,gold=row['reference'],category=row['category'])
         for row in answered for v in [row['answer'],row['answer'] or row['raw']]]
    scorer=rescore(tmp)
    for i,row in enumerate(answered):
        row.update(f1=tmp[2*i]['locomo_f1'],fallback_f1=tmp[2*i+1]['locomo_f1'])
    table={name:dict(**metrics(rows),vs_bare=contrast(rows,arms['bare'])) for name,rows in arms.items()}
    by_scene={ns:{m:metrics([r for r in rows if r['ns']==ns]) for m,rows in arms.items()} for ns in checks}
    by_type={k:{m:metrics([r for r in rows if r['category']==k]) for m,rows in arms.items()} for k in (1,2,3,4)}
    changes=[dict(arm=name,ns=r['ns'],index=r['index'],question=r['question'],valid=r['valid'],
             added=sorted(set(r['sources'])-set(b['sources'])),removed=sorted(set(b['sources'])-set(r['sources'])),
             added_gold=sorted((set(r['sources'])-set(b['sources']))&set(r['gold'])),
             removed_gold=sorted((set(b['sources'])-set(r['sources']))&set(r['gold'])),
             before=b.get('answer'),after=r.get('answer'),before_status=b.get('status'),after_status=r.get('status'))
             for name in ARMS for r,b in zip(arms[name],arms['bare']) if r['sources']!=b['sources']]
    followup,dev_rows=exposure_dev()
    snapshot=EXP/(OUT.name+'.json')
    writing=not snapshot.exists()
    for path,obj in [(OUT/'cases.json',arms),(OUT/'opportunities.json',opportunities),
                     (OUT/'changes.json',changes),(OUT/'dev-exposure'/'scores.json',dev_rows)]:
        if writing:
            save(path,obj)
        else:
            assert read(path)==obj
    if writing:
        write_csv(answered)
    miss=[x for x in opportunities if x['missing']]
    pattern=dict(incomplete=len(miss),missing=sum(len(x['missing']) for x in miss),
                 missing_shown_before=sum(x['shown_before'] for x in miss),
                 missing_shown_with_seed=sum(x['shown_with_seed'] for x in miss),
                 questions_cited_before=sum(x['cited_before']>0 for x in miss),
                 questions_pair_reachable=sum(x['reachable_by_seed']>0 for x in miss),
                 questions_pair_activated=sum(x['missing_linked']>0 for x in miss),
                 missing_cited_before=sum(x['cited_before'] for x in miss),
                 missing_pair_reachable=sum(x['reachable_by_seed'] for x in miss),
                 ideal_extra_recall_points={k:100*mean(x[k]/x['gold_count'] for x in opportunities)
                                            for k in ('shown_with_seed','cited_before','reachable_by_seed')},
                 interpretation='Post hoc diagnostics with fixed history and seeds. Count question-source pairs. '
                     'Optimistic bound for adding every reachable missing source without removing any gold source. '
                     'This excludes incidental changes when other records are repacked. No evaluation feedback is learned.')
    cost=jlines(OUT/'candidate_queries.jsonl')
    docs=read(EXP/'locomo-deepseek-flash-96-20261213.json')
    totals=docs['costs']['by_method_stage']['project/build']
    link=sum(r['estimated_cny'] for k,r in docs['costs']['by_phase'].items() if k.endswith('/linking'))
    report=dict(status='complete offline pilot',recorded=datetime.now().astimezone().isoformat(),
        protocol=read(OUT/'protocol.json'),training=checks,split=read(OUT/'split.json'),overlap=overlap,lock=read(OUT/'lock.json'),
        test=table,by_dialogue=by_scene,by_type=by_type,exposure_dev=followup,
        contrasts={a+'_vs_'+b:contrast(arms[a],arms[b]) for a,b in
                   [('combined','static'),('combined','related'),('combined','shown'),('cited','rank_matched'),
                    ('cited','shuffled'),('pair_only','cited')]},
        opportunities=pattern,usage=usage,new_model_api_calls=0,new_model_api_yuan=0,
        support_retrieval=read(OUT/'support-cost.json'),test_retrieval=read(OUT/'sealed.json'),
        embedding_cost=dict(batches=len(cost),input_tokens=sum(sum(b['input_tokens']) for b in cost),
                            output_tokens=0,request_seconds=sum(b['seconds'] for b in cost)),
        build=dict(new_graph_generation_calls=0,reused=(BASE/'project').relative_to(ROOT).as_posix(),historical_build=totals,
            historical_content_edge_yuan=link,description='Pre-existing DeepSeek notes and BF16 embedding vectors. '
            'The original static graph is only accessed in the static arm. No paid API. DCU rental not included.'),
        scoring='Primary: average recall per question, exclude invalid original source IDs. Complete is all sources. '
            'All 96 are in answer scoring. Answer F1 x100 uses the original LoCoMo function. Missing JSON answer counts as '
            'blank, sensitivity retains the raw reply instead. Exact same prompt = one greedy 4B generation. '
            'Secondary blind judge uses frozen semantic rubric and the same 4B. Unparsed judges count zero. No rerolls.',
        limitations=['Historical cohort already inspected in previous studies. Same three dialogues, isolated question IDs. '
            'No new-user claim. Ordered support is simulated. Screening uses only question text and IDs plus category eligibility. '
            'Different questions may concern overlapping events, which is allowed. No training on answer/evidence labels.',
            'Only the frozen logged history feeds learning. Multi-source means cited by the model, not user-confirmed. '
            'Reachability is post hoc, uses no new retrieval. Token totals include end markers, exclude padding. '
            'The strict parser can penalize otherwise correct unstructured responses. Do not compare 4B self-judgments against DeepSeek judgments.',
            'Initial plan for 50+20 failed exclusion on conv-26. Kept thresholds, reduced cohort, reused candidate embeddings only. '
            'After screening, a manual text-only exclusion removed suspected related prompts before training.'],
        scorer_sha256=digest(scorer),seconds_offline_audit=perf_counter()-start)
    if writing:
        save(OUT/'summary.json',report)
    else:
        saved=read(OUT/'summary.json')
        for k in ('recorded','seconds_offline_audit'):
            report[k]=saved[k]
        assert json.loads(json.dumps(report))==saved
    report['artifacts']={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(OUT.rglob('*'))
                         if p.is_file() and p.suffix in ('.json','.jsonl','.py','.gz','.npz','.log','.csv','.exit','.sha256')}
    report['source_code']={p.relative_to(ROOT).as_posix():digest(p) for p in [ROOT/'associative_memory/cocitation.py',
            ROOT/'associative_memory/exposure.py',ROOT/'tests/test_exposure.py',ROOT/'tests/test_cocitation.py',
            *sorted(Path(__file__).resolve().parent.glob('*.py'))]}
    if writing:
        save(snapshot,report)
    else:
        assert json.loads(json.dumps(report))==read(snapshot)
        print('Verified existing report without changing the archive.')
    print('Development only',[(m,v['recall'],v['vs_bare']['contexts_changed']) for m,v in followup['table'].items()])
    print('Opportunity',pattern)
    for m,v in table.items():
        print(m,round(v['recall'],3),v['complete'],round(v.get('f1',0),3),v.get('self_judged_correct'),v['vs_bare']['recall'])


if __name__=='__main__':
    evaluate()
