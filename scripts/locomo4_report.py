"""Read-only receipt audit and paired A-MEM F1 table. No model calls."""
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
from statistics import mean


def read(path):
    return json.loads(path.read_bytes())


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def cost(folder,first_pass=False):
    counts=Counter()
    detail=[]
    for p in sorted(folder.glob('*.json')):
        record=read(p)
        first=record['attempts'][0]['rows']
        if first_pass:
            if len(record['attempts'])!=1 or record['results']!=[r['text'] for r in first]:
                raise ValueError(f'First completion lost in {p}')
            counts['reused_rows']+=len(record['reused_indices'])
            counts['new_rows']+=len(first)-len(record['reused_indices'])
        counts['unique_requests']+=len(first)
        accepted=set()
        for batch in record['attempts']:
            counts['batches']+=1
            counts['seconds']+=batch['seconds']
            for row in batch['rows']:
                counts['attempts']+=1
                for k in ('input_tokens','output_tokens'):
                    counts[k]+=row[k]
                    counts['max_'+k]=max(counts['max_'+k],row[k])
                counts['length_stops']+=int(row['finish']=='length')
                counts['constrained']+=int(batch['constrained'])
                counts['rejected']+=int('error' in row)
                if 'error' in row:
                    detail.append(dict(file=p.name,index=row['index'],error=row['error']))
                    if not first_pass:
                        continue
                if ((not first_pass and (row['finish']!='eos' or row['stop'] not in (248046,248044)))
                        or row['output_tokens']>row['limit'] or row['padded']+row['limit']>32768):
                    raise ValueError(f'Invalid output in {p}')
                if row['finish']!='eos':
                    counts['non_eos']+=1
                if row['messages']!=first[row['index']]['messages']:
                    raise ValueError('Retry request changed')
                accepted.add(row['index'])
        if accepted!=set(range(len(first))) or len(first)!=len(record['results']):
            raise ValueError(f'Missing validated output in {p}')
    unresolved=[]
    for p in sorted(folder.glob('*.retry')):
        if p.with_suffix('.json').exists():
            continue
        unresolved.append(p.name)
        for batch in read(p)['attempts']:
            counts['incomplete_batch_seconds']+=batch['seconds']
            for row in batch['rows']:
                counts['incomplete_input_tokens']+=row['input_tokens']
                counts['incomplete_output_tokens']+=row['output_tokens']
    return dict(**counts,errors=detail,unresolved_batch_logs=unresolved)


def scores(rows):
    return dict(n=len(rows), f1=100*mean(x['metrics']['f1'] for x in rows),
                exact=100*mean(x['metrics']['exact_match'] for x in rows))


def summary(out):
    first_pass=out.name=='first'
    base=out.parent if first_pass else out
    co=read(base/'cohort.json')
    source=Path('data/locomo/locomo10.json')
    if hashfile(source)!=co['source_sha256']:
        raise ValueError('LoCoMo file changed')
    data=read(source)
    wanted={(ns,i):data[spec['profile']]['qa'][i] for ns,spec in co['cohorts'].items() for i in spec['indices']}
    groups={name:{k for k,q in wanted.items() if q['category']==cat} for name,cat in
            [('multi_hop',1),('temporal',2),('open_domain',3),('single_hop',4),('adversarial',5)]}
    common=set(wanted)-groups['adversarial']
    if len(common)!=96 or len(wanted)!=120:
        raise ValueError('Invalid cohort')
    costs={}
    report=dict(recorded=datetime.now().astimezone().isoformat(),status='in_progress',protocol=read(base/'protocol.json'),
                dialogue_sizes={},logical_counts={k:len(v) for k,v in groups.items()},
                source='LoCoMo, original dialogue and question indices. Separate loaders. A-MEM score_prediction F1 x100.',
                scope='Local BF16 adaptation of author implementations on a fixed 3-dialogue subset. '
                      'LightMem combined top 60 skips adversarial items. No paper-wide or cross-model claim.',
                billing='Existing SCNet instance. No model API calls. No instance price available.',
                costs=costs,tables={},exit_codes={p.stem:int(p.read_text()) for p in out.glob('*.exit') if p.stat().st_size})
    if first_pass:
        report['policy']='First model output including malformed and length-limited text. The rejected field counts initial transport flags only. No filtering based on scores or response validity.'
        report['adapter']={p.name:hashfile(p) for p in base.glob('locomo4*.py')}
        report['lightmem/settings']=read(base/'lightmem/settings.json')
    for p in (base/'lightmem').glob('*-plan.json'):
        plan=read(p)
        ids={t['dia_id'] for g in plan['groups'] for t in g['conversion']['speaker_list'] if t.get('dia_id')}
        report['dialogue_sizes'][plan['ns']]=dict(source_turns=plan['turns'],writer_requests=plan['requests'],
                                                 represented_turns=len(ids),segmentation_cumulative_seconds=plan['cumulative_seconds'])
    for method in ('amem','lightmem'):
        for folder in sorted((out/method).iterdir()):
            if folder.is_dir() and (folder.name in ('analyze','evolve','query','answer')
                                    or folder.name.endswith(('-extract','-update'))):
                costs[folder.relative_to(out).as_posix()]=cost(folder,first_pass)
    if first_pass:
        # Updates reused by exact prompt have no newly generated batch. The full
        # replay list includes both reused and fresh outputs, so report separately.
        report['update_logical_usage']={}
        for p in (out/'lightmem').glob('*-updates.json'):
            calls=read(p)
            report['update_logical_usage'][p.stem]=dict(count=len(calls),
                input_tokens=sum(r['input_tokens'] for r in calls),output_tokens=sum(r['output_tokens'] for r in calls),
                length_stops=sum(r['finish']=='length' for r in calls))
    for n in ['lightmem/settings','amem/progress','lightmem/build','amem/analysis-complete']:
        if (out/(n+'.json')).is_file():
            report[n]=read(out/(n+'.json'))
    methods={}
    for method in ('amem','lightmem'):
        path=out/method/'scores.json'
        if not path.exists():
            continue
        record=read(path)
        rows={(r['ns'],r['index']):r for r in record['questions']}
        if set(rows)!=(set(wanted) if method=='amem' else common) or len(rows)!=len(record['questions']):
            raise ValueError('Missing or duplicate question')
        for key,r in rows.items():
            if (r['question']!=wanted[key]['question'] or r['category']!=wanted[key]['category']
                    or not 0<=r['metrics']['f1']<=1):
                raise ValueError(key)
        table=dict(common=scores([rows[k] for k in sorted(common)]),all_scored=scores(list(rows.values())),
                   by_category={k:scores([rows[q] for q in sorted(ids)]) for k,ids in groups.items() if ids<=rows.keys()},
                   by_dialogue={ns:scores([rows[k] for k in sorted(common) if k[0]==ns]) for ns in co['cohorts']})
        if method=='amem':
            table.update(verified_requests=record['verified_requests'],failures=record['failures'],
                         c5_correct=sum(rows[k]['metrics']['adversarial_correct'] for k in groups['adversarial']))
        else:
            table['seconds']=record['seconds']
        methods[method]=rows
        report['tables'][method]=table
    if len(methods)==2:
        delta=[methods['amem'][k]['metrics']['f1']-methods['lightmem'][k]['metrics']['f1'] for k in sorted(common)]
        report['amem_minus_lightmem']=dict(points=100*mean(delta),wins=sum(x>0 for x in delta),
                                           ties=delta.count(0),losses=sum(x<0 for x in delta))
        report['status']='scored'
    return report


if __name__=='__main__':
    folder=Path(sys.argv[1])
    result=summary(folder)
    save=folder/sys.argv[2]
    with save.open('x',encoding='utf8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
        f.write('\n')
    print(result['status'],result['recorded'],{k:v.get('unique_requests',0) for k,v in result['costs'].items()})
    print(result['tables'])
