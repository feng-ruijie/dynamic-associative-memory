"""Offline verification, common LoCoMo rescoring and cost accounting of the completed run."""
from collections import Counter,defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import mean,median
from types import SimpleNamespace
import csv
import json
import runpy
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
METHODS=('project','lightmem','amem')
TYPES={1:'多跳',2:'时间',3:'开放域',4:'单跳'}
def read(p):
    return json.loads(p.read_bytes())
def write(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
def digest(p):
    with p.open('rb') as f:
        h=sha256()
        for part in iter(lambda:f.read(1<<20),b''):
            h.update(part)
        return h.hexdigest()
def rel(p):
    return p.resolve().relative_to(ROOT).as_posix()
def canonical(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def fees(base,plan):
    files=sorted((base/'receipts').glob('*/*/*/*.json'))
    phase=defaultdict(Counter)
    role=defaultdict(Counter)
    ids=set()
    receipts={}
    index=[]
    metadata=[]
    times=defaultdict(list)
    models=Counter()
    for f in files:
        r=read(f)
        ref=r['id']
        assert f==base/'receipts'/(ref+'.json')
        m,ns,k,tag=ref.split('/')
        request,resp=r['request'],r['response']
        assert request['model']==plan['model'] and request['thinking']=={'type':'disabled'}
        assert request['max_tokens']==(16000 if k in ('extract','update') else 4096)
        assert sha256(canonical(request).encode()).hexdigest()==r['request_sha256']
        assert len(resp['choices'])==1 and resp['id'] not in ids
        ids.add(resp['id'])
        models[resp['model']]+=1
        choice=resp['choices'][0]
        usage=resp['usage']
        assert not choice['message'].get('reasoning_content')
        p,o=usage['prompt_tokens'],usage['completion_tokens']
        assert p+o==usage['total_tokens']
        hits=usage.get('prompt_cache_hit_tokens',0)
        assert p-hits==usage.get('prompt_cache_miss_tokens',p-hits)
        when=datetime.fromisoformat(r['start'])
        assert when.weekday()>=5 and r['rate_factor']==1
        units=hits*2+(p-hits)*100+o*400
        assert r['cny_units']==units
        arm='judge' if m=='judge' else ('qa' if k in ('answer','query') else 'build')
        part=Counter(calls=1,input_tokens=p,hits=hits,output_tokens=o,
                     total_tokens=p+o,units=units,length_stops=int(choice['finish_reason']=='length'),
                     empty=int(not (choice['message']['content'] or '').strip()),request_seconds=r['seconds'])
        phase[m,ns,k].update(part)
        role[m,arm].update(part)
        times[m,arm,ns].append((when,datetime.fromisoformat(r['end'])))
        response_path=rel(f)
        index.append(dict(id=ref,sha256=digest(f),request_sha256=r['request_sha256'],response_id=resp['id'],
                          path=response_path,finish=choice['finish_reason'],**part))
        if k in ('answer','semantic','query'):
            receipts[ref]=r
        if m=='amem' and k in ('analysis','evolution'):
            try:
                val=json.loads(choice['message']['content'])
                if k=='analysis':
                    if not all(val.get(t) for t in ('context','keywords','tags')):
                        metadata.append([ref,'empty metadata'])
                elif val.get('should_evolve') and 'update_neighbor' in (val.get('actions') or []):
                    if any(len(val.get(t,[]))!=min(int(tag),5) for t in ('new_tags_neighborhood','new_context_neighborhood')):
                        metadata.append([ref,'different neighbor count'])
            except (ValueError,KeyError,TypeError,AttributeError):
                metadata.append([ref,'not plain valid JSON of expected type'])
    ledger=read(base/'funds.json')
    assert not ledger['reserved'] and ledger['completed']==len(files)
    for (m,ns,k),group in phase.items():
        log=ledger['phase_costs']['/'.join((m,ns,k))]
        assert all(group[x]==log[y] for x,y in [('calls','calls'),('units','units'),('hits','hits'),
                   ('length_stops','length'),('input_tokens','prompt'),('output_tokens','completion')])
    assert sum(v['units'] for v in role.values())==ledger['spent']
    assert set(models)=={plan['model']} and role['judge','judge']['calls']==288
    for ns,spec in plan['cohort'].items():
        n=spec['turns']
        for arm,k,count in [('amem','analysis',n),('amem','evolution',n),('amem','query',32),
                            ('project','retained_notes',(n+3)//4),('project','linking',n-1)]:
            assert phase[arm,ns,k]['calls']==count
        for arm in METHODS:
            assert phase[arm,ns,'answer']['calls']==32
        light=read(base/'lightmem'/ns/'build.json')
        assert phase['lightmem',ns,'extract']['calls']==light['segments']
        assert phase['lightmem',ns,'update']['calls']==light['unique_updates']
        assert light['plan_sha256']==digest(base/'lightmem'/(ns+'-plan.json'))
    for method in METHODS:
        assert role[method,'qa']['calls']==(192 if method=='amem' else 96)
    errors=[]
    for e in (base/'errors').rglob('*.json'):
        record=read(e)
        f=base/'receipts'/e.relative_to(base/'errors')
        assert f.exists() and record['request_sha256']==read(f)['request_sha256']
        errors.append(dict(request=e.relative_to(base/'errors').as_posix(),**record))
    def show(v):
        return dict(**v,estimated_cny=v['units']/1e8)
    durations={}
    for key,spans in times.items():
        a=min(t[0] for t in spans)
        b=max(t[1] for t in spans)
        durations['/'.join(key)]=dict(start=a.isoformat(),end=b.isoformat(),span_seconds=(b-a).total_seconds())
    total=Counter()
    for v in role.values():
        total.update(v)
    return dict(by_phase={'/'.join(k):show(v) for k,v in phase.items()},
        by_method_stage={'/'.join(k):show(v) for k,v in role.items()},total=show(total),models=dict(models),
        clocks=durations,network_errors=errors,amem_diagnostics=dict(Counter(x[1] for x in metadata))),index,receipts,metadata


def validate(base,plan,corpus,receipts):
    rows=[]
    locked=read(base/'judge/locked.json')
    prompts=read(base/'judge/rubric.json')
    assert digest(base/'judge/rubric.json')==locked['rubric']
    for key,h in locked['inputs'].items():
        assert digest(base/key)==h
    assert len(locked['inputs'])==9
    graded=read(base/'judge/graded.json')['rows']
    assert len(graded)==288
    labels={}
    for i,row in enumerate(graded):
        key=(row['arm'],row['ns'],row['index'])
        assert list(key)==locked['anonymous_order'][i] and i==row['position'] and key not in labels
        r=receipts[f'judge/blind/semantic/{i:03}']
        assert r['request_sha256']==row['receipt']
        assert r['request']['messages']==[dict(role='system',content=prompts['prompt']),
            dict(role='user',content=canonical({k:row[k] for k in ['question','reference','candidate']}))]
        assert row['raw']==r['response']['choices'][0]['message']['content']
        try:
            parsed=json.loads(row['raw'])['label']
        except (ValueError,KeyError,TypeError):
            parsed=None
        assert (parsed if parsed in ('CORRECT','WRONG') else None)==row['label']
        labels[key]=row
    for method in METHODS:
        for ns,part in plan['cohort'].items():
            dest=base/method/ns
            sample=corpus[part['profile']]
            assert sample['sample_id']==ns and read(dest/'status.json')['stage']=='complete'
            answers=read(dest/'answers.json')
            assert [r['index'] for r in answers]==part['indices']
            if method=='lightmem':
                bank=read(dest/'post.json')
            for a in answers:
                idx=a['index']
                gold=sample['qa'][idx]
                judged=labels[method,ns,idx]
                assert a['question']==gold['question']==judged['question']
                assert a['category']==gold['category']==judged['category'] and gold['category'] in TYPES
                assert judged['reference']==str(gold['answer']) and judged['candidate']==str(a['prediction'])
                r=receipts[f'{method}/{ns}/answer/{idx}']
                req=r['request']['messages']
                text=r['response']['choices'][0]['message'].get('content') or ''
                assert gold['question'] in req[-1]['content']
                u=r['response']['usage']
                inp,out=u['prompt_tokens'],u['completion_tokens']
                if method=='lightmem':
                    assert req==a['messages'] and len(a['evidence'])==60 and text==a['prediction']
                    assert all(bank[x['id']]['memory']==x['payload']['memory'] and
                               x['payload']['memory'] in req[0]['content'] for x in a['evidence'])
                    sources=[x['payload'].get('anchor_dia_id') for x in a['evidence']]
                else:
                    try:
                        pred=json.loads(text)['answer']
                    except (ValueError,TypeError,KeyError):
                        pred=text if method=='amem' else ''
                    assert pred==a['prediction'] or (method=='project' and a.get('invalid_answer') and not a['prediction'])
                    if method=='project':
                        t=a['retrieval']
                        assert t['context_tokens']<=2000 and t['context'] in req[-1]['content']
                        sources=t['source_ids']
                    else:
                        assert a['context'] in req[-1]['content'] and len(a['references']['sources'])==10
                        qr=receipts[f'amem/{ns}/query/{idx}']
                        inp+=qr['response']['usage']['prompt_tokens']
                        out+=qr['response']['usage']['completion_tokens']
                        sources=a['references']['sources']
                rows.append(dict(method=method,ns=ns,index=idx,category=gold['category'],question=gold['question'],
                            gold=gold['answer'],evidence_ids=gold.get('evidence',[]),candidate=str(a['prediction']),
                            returned_source_ids=sources,semantic=judged['label'],reason=judged['reason'],
                            judge_position=judged['position'],input_tokens=inp,output_tokens=out,
                            finish=r['response']['choices'][0]['finish_reason']))
    assert len(rows)==len(labels)==288
    return rows


def rescore(rows):
    scorer=ROOT/'.local/baselines/locomo_evaluation.py'
    assert digest(scorer)=='8e3be5d57ff2ff9ec5cd05939592f468c5f3f1fd95d13e431932bdf6bf0fd6fd'
    sys.path.append(str(ROOT/'.local/amem_env/Lib/site-packages'))
    sys.modules.setdefault('bert_score',SimpleNamespace(score=None))
    fn=runpy.run_path(str(scorer))['eval_question_answering']
    scores,_,_=fn([dict(answer=r['gold'],prediction=r['candidate'],category=r['category']) for r in rows])
    def words(s):
        return set(str(s).lower().translate(str.maketrans('.,!?','    ')).split())
    for q,score in zip(rows,scores,strict=True):
        u,v=words(q['candidate']),words(q['gold'])
        q.update(locomo_f1=float(score),amem_f1=2*len(u&v)/(len(u)+len(v)) if u and v else 0.)
    return scorer


def stats(rows):
    good=sum(r['semantic']=='CORRECT' for r in rows)
    invalid=sum(r['semantic'] is None for r in rows)
    return dict(n=len(rows),correct=good,invalid=invalid,semantic_pct=100*good/len(rows),
                upper_pct=100*(good+invalid)/len(rows),locomo_f1=100*mean(r['locomo_f1'] for r in rows),
                amem_token_f1=100*mean(r['amem_f1'] for r in rows),
                mean_qa_tokens=mean(r['input_tokens']+r['output_tokens'] for r in rows),
                median_qa_tokens=median(r['input_tokens']+r['output_tokens'] for r in rows))


def report(base):
    t=time.perf_counter()
    plan=read(base/'protocol.json')
    dataset=ROOT/'data/locomo/locomo10.json'
    assert digest(dataset)==plan['source_sha256']
    costs,index,receipts,issues=fees(base,plan)
    rows=validate(base,plan,read(dataset),receipts)
    scorer=rescore(rows)
    scores={}
    builds={}
    for method in METHODS:
        group=[r for r in rows if r['method']==method]
        assert Counter(r['category'] for r in group)==dict.fromkeys(TYPES,24)
        scores[method]=dict(overall=stats(group),
                  category={name:stats([r for r in group if r['category']==k]) for k,name in TYPES.items()},
                  conversation={ns:stats([r for r in group if r['ns']==ns]) for ns in plan['cohort']})
        builds[method]={}
        for ns in plan['cohort']:
            p=base/method/ns
            status=read(p/'status.json')
            if method=='amem':
                verified=read(p/status['verification']/'requests.json')
                assert len(verified)==2*(plan['cohort'][ns]['turns']+32)
                assert all(req==read(base/'receipts'/method/ns/k/(str(idx)+'.json'))['request_sha256']
                           for k,idx,req in verified)
                native=read(p/status['verification']/'scores.json')
                assert not native['cached_samples'] and native['total_questions']==32
                assert all(abs(r['amem_f1']-s['metrics']['f1'])<1e-10 for r,s in
                           zip([r for r in group if r['ns']==ns],native['individual_results'],strict=True))
            builds[method][ns]=dict(status=status,build=read(p/'build.json') if method!='amem' else None)
    paired={}
    for a,b in [('project','lightmem'),('project','amem'),('lightmem','amem')]:
        pairs=Counter()
        for x,y in zip([r for r in rows if r['method']==a],[r for r in rows if r['method']==b],strict=True):
            assert (x['ns'],x['index'])==(y['ns'],y['index'])
            pairs[str(x['semantic'])+'/'+str(y['semantic'])]+=1
        paired[a+'_vs_'+b]=dict(pairs)
    shared=defaultdict(list)
    for r in rows:
        shared[r['ns'],r['index'],r['candidate']].append(r)
    duplicates=[v for v in shared.values() if len(v)>1]
    disagreement=[[(x['method'],x['ns'],x['index'],x['semantic']) for x in v] for v in duplicates
                  if len({x['semantic'] for x in v})>1]
    integrity=dict(repeated_identical_answers=len(duplicates),inconsistent_judgments=disagreement,
                   unique_judgment_requests=len({r['request_sha256'] for r in receipts.values()
                                                  if r['id'].startswith('judge/')}),
                   project_invalid_citations=sum(bool(q.get('invalid_citations')) for ns in plan['cohort']
                      for q in read(base/'project'/ns/'answers.json')),
                   project_invalid_answers=sum(bool(q.get('invalid_answer')) for ns in plan['cohort']
                      for q in read(base/'project'/ns/'answers.json')))
    counts=[r['context'].count('talk start time:') for ns in plan['cohort']
            for r in read(base/'amem'/ns/'answers.json')]
    integrity.update(amem_mean_injected_entries_including_link_repetitions=mean(counts),
                     amem_range_injected_entries=[min(counts),max(counts)])
    for m in METHODS:
        answer_tokens=[r['response']['usage']['prompt_tokens'] for k,r in receipts.items()
                       if k.startswith(m+'/') and '/answer/' in k]
        assert len(answer_tokens)==96
        integrity[m+'_answer_inputs']=dict(minimum=min(answer_tokens),maximum=max(answer_tokens),mean=mean(answer_tokens))
    clocks={}
    for m in METHODS:
        for ns in plan['cohort']:
            a=costs['clocks'][f'{m}/build/{ns}']
            b=costs['clocks'][f'{m}/qa/{ns}']
            clocks.setdefault(m,{})[ns]=dict(
                first_build_request_to_first_qa_seconds=(datetime.fromisoformat(b['start'])-datetime.fromisoformat(a['start'])).total_seconds(),
                qa_span_seconds=b['span_seconds'])
    write(base/'time-spans.json',clocks)
    write(base/'receipt-manifest.json',index)
    write(base/'evolution-flags.json',issues)
    write(base/'question-review.json',rows)
    with (base/'questions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@')) else v)
                             for k,v in row.items()})
    summary=dict(status='complete',recorded=datetime.now().astimezone().isoformat(),
        protocol=plan,scores=scores,paired=paired,builds=builds,costs=costs,integrity=integrity,
        method_spans=clocks,
        judge=read(base/'judge/rubric.json'),judge_seconds=read(base/'judge/graded.json')['seconds'],
        scope='Three dialogues. Paired comparison of end-to-end systems with separate native readers, retrieval, embeddings and ingestion. '
              'Not paper scores or a controlled ablation. Same model blind binary judge. 96 equally weighted questions per method. '
              'Invalid labels shown as bounds without retry. LoCoMo upstream eval_question_answering F1 on a 0-100 scale.',
        accounting='DeepSeek Flash usage receipts include cache hits. CNY estimates use published off-peak rates. '
                   'Excludes local embedding/compression, hardware, and prior runs. Stage spans include concurrent work and interruptions. '
                   'Sum of generation call durations is not wall time. Full counts in receipt-manifest.json. A-MEM source IDs list direct top 10 only, context retains linked memories.',
        variations='DeepSeek JSON object mode plus original requested schema in the system text for A-MEM and project. '
                   'Native QA prompt and retrieval for each method; no hand corrections. Project uses the original compact static profile. '
                   'LightMem uses original system-only QA prompt, offline updates and combined top 60. Author helpers adapted to local encoders.',
        price_source='https://api-docs.deepseek.com/zh-cn/quick_start/pricing/',
        scoring_source_sha256=digest(scorer),input_sha256=digest(dataset),offline_audit_seconds=time.perf_counter()-t)
    write(base/'summary.json',summary)
    print(json.dumps({m:t['overall'] for m,t in scores.items()},ensure_ascii=False))
    print(costs['total'])
    return summary


if __name__=='__main__':
    report(Path(sys.argv[1]).resolve())
