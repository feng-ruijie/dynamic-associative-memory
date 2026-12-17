"""Interim audit restricted to the fully returned prespecified primary comparisons."""
from collections import Counter
from pathlib import Path
import json
from .io import RUN,ROOT,now,sha,read,save
from .workspace import OUT,sp,dl
from .workspace_score import intent,prepare_query,from_id,clean,updates,reader,exact,compare
from scripts.return_study.paths import EXP

DEST=RUN/'check'
REPORT=EXP/'scope-workspace-snapshot-20261215.json'


def main():
    initial=read(DEST/'check.json')
    assert initial['digest']==sha(DEST/'sample.jsonl')
    seen={}
    with (DEST/'sample.jsonl').open(encoding='utf8') as f:
        for line in f:
            group=json.loads(line)
            assert group['lock']==sha(OUT/'lock.json')
            for row in group['rows']:
                assert row['key'] not in seen
                seen[row['key']]=row
    lookup={(entry['key'],entry['method']):entry['job'] for entry in read(OUT/'evidence.json')}
    methods={e['job']:e['method'] for e in read(OUT/'evidence.json')}
    done=Counter(methods[k] for k in seen)
    assert all(done[m]==384 for m in ('intent0','intent1','typed_compact','read0','read1','old_format'))
    data=[]
    for item,ref in zip(read(OUT/'input.json'),read(OUT/'labels.json'),strict=True):
        key=item['id']
        def result(name):
            return seen[lookup[key,name]]
        def body(name):
            r=result(name)
            return r['output'] if r['finish']=='eos' else ''
        plans={'typed_compact':sp.decode_fields(body('typed_compact')),'old_format':dl.parse_batch(body('old_format'),4)}
        for i,(query,truth) in enumerate(zip(item['queries'],ref['answers'])):
            parsed=prepare_query(query,intent(result('intent'+str(i))))
            chosen=reader(result('read'+str(i)),'task',1,item['cards'])[0]
            decision={'reader_state':from_id(item['events'],parsed,chosen)}
            for arm,edits in plans.items():
                suggestion=sp.recommend(item['events'],updates(item,edits),parsed) if parsed else None
                decision[arm]=clean(suggestion.plan) if suggestion else None
                decision[arm+'_strict']=decision[arm] if suggestion and suggestion.reason!='invalid' else None
            data.append(dict(id=key,probe=i,domain=ref['project'],target=truth['plan'],results=decision))
    save(DEST/'primary.json',data)
    stats,correct={},{}
    for name in data[0]['results']:
        c=Counter()
        correct[name]=[]
        for row in data:
            value=row['results'][name]
            ok=exact(value,row['target'])
            correct[name].append(ok)
            c['right' if ok else 'extra' if value and value['action']=='clarify' else 'wrong']+=1
        stats[name]=dict(c)
    paired=compare(correct['typed_compact'],correct['reader_state'],data)
    files=list(DEST.glob('*.*'))+[Path(__file__)]+[OUT/name for name in
            ('setup.json','lock.json','labels.json','evidence.json','input.json','jobs.json')]
    total=Counter()
    for r in seen.values():
        total.update(input_tokens=r['input_tokens'],output_tokens=r['output_tokens'],caps=int(r['finish']=='length'))
    save(REPORT,dict(status='intermediate',recorded=read(REPORT)['recorded'] if REPORT.exists() else now(),
        raw=DEST.relative_to(ROOT).as_posix(),snapshot=initial,complete_methods=done,answers=stats,
        paired=paired,tokens=total,limits='Only arms at all 384 histories are scored. Other arms pending. '
         'Never add this snapshot to final cost or count it as another dataset.',
        artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in files}))
    print(sha(REPORT),stats,paired,total)


if __name__=='__main__':
    assert __debug__
    main()
