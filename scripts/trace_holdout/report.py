"""Score only completed arms. The public holdout is diagnostic after this report."""
from collections import Counter,defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter
import json

import numpy as np

from . import verify,trial
from scripts.contextual_trial import prepare
from scripts.contextual_trial.verify_pilot import verify_case
from scripts.contextual_trial.common import now,read,digest,question
from scripts.friends_bench.report import csv_bytes,save

ROOT=verify.ROOT
OUT=verify.OUT
SUMMARY=ROOT/'benchmarks/reproduction/experiments/dialsim-trace-holdout-20261214.json'


def paired_interval(rows,deltas):
    # Resample entire question families within each show. Preserve every date.
    grouped=defaultdict(lambda:defaultdict(list))
    for r,d in zip(rows,deltas,strict=True):
        grouped[r['show']][r['body']].append(d)
    rng=np.random.default_rng(20261214)
    num=np.zeros(10000)
    den=np.zeros(10000)
    for family in grouped.values():
        sums=np.asarray([sum(group) for group in family.values()])
        lengths=np.asarray([len(group) for group in family.values()])
        draws=rng.integers(len(family),size=(10000,len(family)))
        num+=sums[draws].sum(axis=1)
        den+=lengths[draws].sum(axis=1)
    return np.percentile(100*num/den,[2.5,97.5]).tolist()


def compare(rows,x,y,label,interval=True):
    diffs=[int(r['arms'][x][label] is True)-int(r['arms'][y][label] is True) for r in rows]
    result=dict(points=100*mean(diffs),wins=diffs.count(1),losses=diffs.count(-1),ties=diffs.count(0))
    if interval:
        result['cluster95']=paired_interval(rows,diffs)
    return result


def metrics(rows,with_ci=True):
    if not rows:
        return dict(n=0)
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        groups[row['show'],row['body']].append(i)
    arms={}
    for m in trial.ARMS:
        values=[r['arms'][m] for r in rows]
        static=[r['arms']['static'] for r in rows]
        entry=dict(context_changed=sum(a['key']!=b['key'] for a,b in zip(values,static)),
                   note_changed=sum(a['note']!=b['note'] for a,b in zip(values,static)),
                   source_set_changed=sum(set(a['selected'])!=set(b['selected']) for a,b in zip(values,static)),
                   mean_tokens=mean(a['tokens'] for a in values),max_tokens=max(a['tokens'] for a in values),
                   model_input=sum(a['input_tokens'] for a in values),model_output=sum(a['output_tokens'] for a in values),
                   truncated=sum(a['finish']!='eos' for a in values))
        for field in ('official','strict'):
            flags=[int(v[field] is True) for v in values]
            entry[field]=dict(correct=sum(flags),accuracy=100*mean(flags),
                 invalid=sum(v[field] is None for v in values),
                 equal_body_accuracy=100*mean(mean(flags[i] for i in group) for group in groups.values()),
                 paired_minus_arm=compare(rows,'paired',m,field,with_ci))
        arms[m]=entry
    return dict(n=len(rows),clusters=len(groups),arms=arms)


def audit():
    assert all((OUT/f'{stage}.exit').read_text().strip()=='0' for stage in ('register','infer','grade'))
    validation=read(OUT/'verified.json')
    released=read(OUT/'released.json')
    assert validation['lock']==digest(OUT/'lock.json')==released['lock']==verify.LOCK
    assert digest(OUT/'holdout-inputs.tar')==verify.INPUTS and digest(OUT/'retrieval.tar.xz')==verify.RETRIEVAL
    assert digest(Path(verify.__file__))==validation['script']
    assert all(digest(OUT/k)==v for k,v in read(OUT/'lock.json')['modules'].items())
    prefix=(OUT/'bigbang/answers.jsonl').read_bytes().splitlines(keepends=True)[:23]
    assert len(prefix)==23 and sha256(b''.join(prefix)).hexdigest()==released['prefix']
    assert sum(len(json.loads(line)['rows']) for line in prefix)==276
    costs={}
    rows=[]
    for ns in trial.CORPORA:
        d=OUT/ns
        assert released['seal'][ns]==digest(d/'answered.json')
        assert digest(d/'sealed.json')==validation['results'][ns]['seal']
        assert read(d/'answered.json')['time']<released['released']<read(d/'grade-lock.json')['time']
        assert read(d/'answered.json')['code']==digest(OUT/'generate.py')
        assert read(d/'grade-lock.json')['code']==digest(OUT/'grade.py')
        refs={str(x['test_idx']):json.loads(x['info'])['golden_answer']
              for x in prepare.getrows(ns,'test',['test_idx','info'])}
        assert refs==read(d/'refs.json')
        train,test=prepare.inputs(ns)
        bodies=Counter(question(r['prompt']) for r in train)
        answers,labels,cost=verify_case(OUT,ns,ns)
        lock=read(d/'sealed.json')
        assert len(answers)==len(labels)==cost['reader']['requests']==lock['jobs']
        assert not cost['reused_reader'] and not cost['reused_judge']
        assert all(a['limit']==2048 and a['output_tokens']<=2048 for a in answers.values())
        for g in ('answers','judge27'):
            done=[r for s in (d/(g+'.jsonl')).read_bytes().splitlines() for r in json.loads(s)['rows']]
            assert len(done)==len({r['key'] for r in done})
            assert all(x['padded_input']+x['limit']<=16000 and x['input_tokens']<=x['padded_input'] and
                       x['output_tokens']<=x['limit'] and (x['finish']=='eos')==(x['stop_id'] is not None)
                       for x in done)
        costs[ns]=dict(**cost,retrieval=lock,model=read(d/'answered.json')['model'],
                       judge_model=read(d/'graded.json')['model'],reader_seconds=read(d/'answered.json')['seconds'])
        for q,item in zip(test,read(d/'retrieval.json'),strict=True):
            assert q['test_idx']==item['id']
            body=question(q['input_prompt'])
            row=dict(show=ns,id=item['id'],body=body,train_count=bodies[body],
                     question=q['input_prompt'],reference=refs[str(item['id'])],arms={})
            for name,arm in item['arms'].items():
                key=arm['key']
                a=answers[key]
                assert int(key.split(':')[0])==item['id']
                row['arms'][name]=dict(key=key,note=arm['trace']['note'],selected=arm['selected'],
                    tokens=arm['tokens'],input_tokens=a['input_tokens'],output_tokens=a['output_tokens'],
                    finish=a['finish'],answer=a['text'],**labels[key])
            rows.append(row)
    assert len(rows)==121
    return rows,costs


def main():
    started=perf_counter()
    rows,costs=audit()
    flat=[dict(**{k:x for k,x in r.items() if k!='arms'},arm=m,**a) for r in rows for m,a in r['arms'].items()]
    assert len(flat)==726
    save(OUT/'rows.csv',csv_bytes(flat))
    changes=[r for r in rows if any(r['arms']['static'][k]!=r['arms']['paired'][k] for k in ('official','strict'))]
    save(OUT/'discordant.json',(json.dumps(changes,ensure_ascii=False,indent=2)+'\n').encode())
    total={k:sum(v[role][k] for v in costs.values() for role in ('reader','judge'))
           for k in ('input_tokens','output_tokens','requests','seconds')}
    trunc=[(r['show'],r['id'],m) for r in rows for m,a in r['arms'].items() if a['finish']!='eos']
    omit={(s,i) for s,i,m in trunc}
    main=metrics(rows)
    report=dict(status='complete',recorded=now(),design=read(OUT/'lock.json'),
        pooled=main,by_show={ns:metrics([r for r in rows if r['show']==ns]) for ns in trial.CORPORA},
        seen=metrics([r for r in rows if r['train_count']],False),novel=metrics([r for r in rows if not r['train_count']],False),
        omitted_in_sensitivity=trunc,
        sensitivity=metrics([r for r in rows if (r['show'],r['id']) not in omit],False),
        cost=costs,total=total,new_api_yuan=0,model_api_calls=0,validation=read(OUT/'verified.json'),
        preprocessing_reused={n:{kind:{k:v for k,v in read(OUT/f'{n}.{kind}.json').items()
              if k not in ('batches','skipped','ids')} for kind in ('build','reply')} for n in trial.CORPORA},
        inference_log={'reader_oom_splits':(OUT/'infer.log').read_text(encoding='utf8').count('OOM before generation returned'),
           'judge_oom_splits':(OUT/'grade.log').read_text(encoding='utf8').count('OOM before generation returned')},
        limitations=['These are held-out shows used only after the protocol was frozen. Official splits, '
          'custom retrieval and local model grading. Earlier question wording and metadata were visible. '
          'Repeated question bodies remain in the primary comparison; most also occur in training. '
          'Evidence budgets are maxima, not a guarantee of equal realized token totals. No online tool actions.',
          'Frozen answers reused across matched prompts within a single test ID. Strict changes both rubric and '
          'question wrapping. Both judges use the same 27B model. A missing label counts as wrong.',
          'The remote job was suspended with 276 reader receipts. During the disconnection it resumed for an '
          'undetermined reason. The 23-batch prefix is byte identical. An initial check used 22 batches, corrected '
          'by counting the actual 276 rows. All 614 prompts matched and were unique within each show. '
          'All capped replies kept, with a matched exclusion only for post hoc sensitivity.',
          'Confidence intervals resample exact question bodies within each show, not independent users. '
          'Only two shows. Static is the pre-specified primary comparison. Do not tune using these results.'],
        seconds_check=perf_counter()-started,
        code={f.relative_to(ROOT).as_posix():digest(f) for f in [*sorted(Path(__file__).parent.resolve().glob('*.py')),
                ROOT/'associative_memory/trace_rank.py',ROOT/'scripts/contextual_trial/verify_pilot.py']},
        artifacts={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    if SUMMARY.exists():
        for k in ('recorded','seconds_check'):
            report[k]=read(SUMMARY)[k]
    save(SUMMARY,(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
    print('Costs',total,'Counterfactual pairs',len(changes))
    for k,v in main['arms'].items():
        print(k,v['official']['correct'],v['strict']['correct'],round(v['mean_tokens'],1),v['official']['paired_minus_arm'])
    print(digest(SUMMARY))


if __name__=='__main__':
    assert __debug__
    main()
