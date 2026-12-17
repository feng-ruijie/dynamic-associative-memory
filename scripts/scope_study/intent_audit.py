"""Keep the shared misclassification visible. Diagnose task choice with supplied reference intent."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import json
from .checkpoint import OUT,DEST,read,sha,sp,dl,updates,reader,from_id,clean,exact,compare,prepare_query,intent
from .io import save,now,receipt,ROOT

REPORT=ROOT/'benchmarks/reproduction/experiments/scope-intent-audit-20261215.json'


def main():
    start=perf_counter()
    keys={(e['key'],e['method']):e['job'] for e in read(OUT/'evidence.json')}
    assert sha(DEST/'sample.jsonl')==read(DEST/'check.json')['digest']
    raw={r['key']:r for line in (DEST/'sample.jsonl').open(encoding='utf8') for r in json.loads(line)['rows']}
    log=[]
    counts=Counter()
    for record,ref in zip(read(OUT/'input.json'),read(OUT/'labels.json'),strict=True):
        def response(k):
            return raw[keys[record['id'],k]]
        output=response('typed_compact')
        decoded=sp.decode_fields(output['output'] if output['finish']=='eos' else '')
        for i,(request,target) in enumerate(zip(record['queries'],ref['answers'],strict=True)):
            parsed=intent(response('intent'+str(i)))
            counts[target['intent']+'/'+(parsed['intent'] if parsed else 'invalid')]+=1
            counts['worker_ok']+=int(bool(parsed and parsed['workers']==target['workers']))
            # Diagnostic changes one input only. No new language-model outputs.
            q=prepare_query(request,target)
            raw_choice=reader(response('read'+str(i)),'task',1,record['cards'])[0]
            reader_plan=from_id(record['events'],q,raw_choice)
            chosen=sp.recommend(record['events'],updates(record,decoded),q)
            forecast=clean(chosen.plan)
            log.append(dict(id=record['id'],index=i,domain=ref['project'],intent=parsed,reference=target,
                        reader=reader_plan,compact=forecast,reason=chosen.reason))
    data=DEST/'supplied-intent.json'
    save(data,log)
    scores={k:[exact(r[k],r['reference']['plan']) for r in log] for k in ('reader','compact')}
    content=dict(diagnostic=True,description='Prespecified primary arms fully returned in a partial run. '
         'Replaced only the shared intent and worker field by annotations in a separate diagnostic. '
         'No answer was regenerated or corrected in the main run. Not end-to-end estimates.',
         done=now(),seconds=perf_counter()-start,n=len(log),confusion=counts,code=sha(Path(__file__)),
         hits={k:sum(v) for k,v in scores.items()},paired=compare(scores['compact'],scores['reader'],log),
         artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in [data,DEST/'sample.jsonl',
                    DEST/'check.json',DEST/'primary.json',Path(__file__),Path(__file__).with_name('checkpoint.py')]})
    receipt(REPORT,dict(status='complete diagnostic',**content))
    print(sha(REPORT),content['hits'],counts)


if __name__=='__main__':
    main()
