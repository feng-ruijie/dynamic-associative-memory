"""New protocol, old questions. Never replace any original decision."""
from pathlib import Path
from time import perf_counter
from collections import Counter
import json,re,sys

from associative_memory.v1 import intent as it
from scripts.scope_study.workspace_score import prepare_query, intent, clean, updates, sp, exact
from scripts.scope_study.io import BASE
from scripts.return_study.grade import parse
from .common import OLD,RUN,read,sha,now,save,receipt,prepare_jobs,key,verify_reader
from .intent_dev import CLEAN,LEGACY

OUT=RUN/'intent-regression'


def build():
    t=perf_counter()
    jobs,links=[],[]
    labels=read(OLD/'labels.json')
    examples=read(OLD/'input.json')
    question=[]
    for row,truth in zip(examples,labels,strict=True):
        assert row['id']==truth['id']
        for i,q in enumerate(row['queries']):
            uid=key('regress',row['id'],i)
            text=q['text']
            question.append(dict(id=uid,previous=row['id'],probe=i,text=text))
            for method,prompt in [('json',it.instruction(text,format='json')),('code',it.instruction(text)),
                                  ('fields',CLEAN+text)]:
                token=key(uid,method)
                links.append(dict(key=uid,job=token,method=method))
                jobs.append(dict(key=token,user=prompt))
    assert len(question)==768 and len(set(j['key'] for j in jobs))==2304
    save(OUT/'input.json',question)
    prepare_jobs(OUT,BASE,jobs,links,31771,dict(questions=len(question),
        previous={name:sha(OLD/name) for name in ('input.json','labels.json','raw.jsonl','evidence.json')},
        hypothesis='All 768 old queries, preserving initial scope writes. Strict parser. Primary new JSON '
        'four-action; independent code and explicit two-field arms. Compare original parser and corrected '
        'deployment plans. No reranking by answers or combination across reader draws. Regression only.',
        input=sha(OUT/'input.json'),seconds=perf_counter()-t,
        development=sha(RUN/'intent-dev/report.json')),sources=(Path(__file__),Path(it.__file__)))


def score():
    t=perf_counter()
    results,cost=verify_reader(OUT)
    config=read(OUT/'setup.json')['protocol']
    assert all(sha(OLD/k)==v for k,v in config['previous'].items())
    assert sha(OUT/'input.json')==config['input']
    historical={r['key']:r for line in (OLD/'raw.jsonl').open(encoding='utf8') for r in json.loads(line)['rows']}
    old={(r['key'],r['method']):r['job'] for r in read(OLD/'evidence.json')}
    keys={(r['key'],r['method']):r['job'] for r in read(OUT/'evidence.json')}
    examples={item['id']:item for item in read(OLD/'input.json')}
    refs={item['id']:item for item in read(OLD/'labels.json')}
    baseline={(r['id'],r['probe']):r['results']['typed_compact'] for r in read(OLD.parent/'check/primary.json')}
    outcomes,measurements=[],{}
    for case in read(OUT/'input.json'):
        ident=case['previous']
        i=case['probe']
        q=examples[ident]['queries'][i]
        ref=refs[ident]['answers'][i]
        old_write=historical[old[ident,'typed_compact']]
        edits=sp.decode_fields(old_write['output'] if old_write['finish']=='eos' else '')
        arms={}
        for method in ('earlier','json','code','fields'):
            r=historical[old[ident,'intent'+str(i)]] if method=='earlier' else results[keys[case['id'],method]]
            if method in ('earlier','fields'):
                obj=intent(r)
            else:
                label=it.parse_model(r['output'],format=method,finished=r['finish']=='eos')
                # Explicit worker unit only. Never use the reference to fill slots.
                match=re.search(r'workers\s*(?:换成|改为|=)?\s*(\d+)',q['text'],re.I)
                obj=None if label.reason else dict(intent=label.action,workers=int(match[1]) if match else None)
            plan=None
            if obj and obj['intent'] in ('repeat','inspect_failure'):
                proposal=sp.recommend(examples[ident]['events'],updates(examples[ident],edits),prepare_query(q,obj))
                plan=clean(proposal.plan)
            if method=='earlier':
                assert plan==baseline[ident,i]
            ok=bool(obj and obj['intent']==ref['intent'])
            both=bool(ok and obj['workers']==ref['workers'])
            hits=exact(plan,ref['plan'])
            arms[method]=dict(fields=obj,plan=plan,intent_correct=ok,slots_correct=both,exact=hits)
            counter=measurements.setdefault(method,Counter())
            counter.update(n=1,correct=ok,fields=both,exact=hits,invalid=int(not obj),
                           input_tokens=r['input_tokens'],output_tokens=r['output_tokens'])
        outcomes.append(dict(id=case['id'],previous=ident,probe=i,arms=arms))
    save(OUT/'scores.json',outcomes)
    receipt(OUT/'report.json',dict(done=now(),seconds=perf_counter()-t,arms=measurements,
            verification=sha(OUT/'scores.json'),code=sha(Path(__file__)),cost=cost,
            limitation='Reuses already seen histories. New prompts run on every query, preserving old writes. '
            'The earlier arm was historical. JSON and code only classify, with typed worker extraction. '
            'Any invalid/scope-mismatched intent counts as a miss. No claim of generalization.'))
    print(dict(measurements))


if __name__=='__main__':
    assert __debug__
    build() if '--build' in sys.argv else score()
