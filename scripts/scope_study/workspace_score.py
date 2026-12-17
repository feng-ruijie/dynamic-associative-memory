"""Verify cold-reopened SQLite state and score first outputs without retries."""
from collections import Counter,defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
from .workspace import sp,dl,sm,OUT,DAY,read,sha,save,now
from .replay_score import reader
from scripts.return_study.grade import parse,compare,exact,read_answers
from scripts.return_study.paths import receipt
from associative_memory.task_journal import TaskJournal
from associative_memory import task_resume


def clean(value):
    return {k:v for k,v in value.items() if k not in ('output','error','options')}


def intent(raw):
    obj=parse(raw['output'])
    if (raw['finish']!='eos' or not obj or set(obj)!={'intent','workers'}
        or obj['intent'] not in ('repeat','inspect_failure') or (obj['workers'] is not None
        and (type(obj['workers']) is not int or obj['workers']<=0))):
        return None
    return obj


def prepare_query(q,fields):
    if not fields:
        return None
    return dict(**q,intent=fields['intent'],override={'workers':fields['workers']} if fields['workers'] else {})


def from_id(events,q,target):
    if not q or target=='INVALID':
        return None
    if target is None:
        return dict(action='clarify')
    return clean(task_resume.plan(events,dict(q,task=target),policy='ask')[0])


def updates(item,edits):
    return [(e['id'],e['day']*DAY,e['view'],e['target'],op) for e,op in zip(item['edits'],edits,strict=True)]


def run():
    t = perf_counter()
    lock = read(OUT/'setup.json')
    assert sha(Path(sp.__file__))==lock['planner']
    answers,elapsed = read_answers(OUT)
    source = read(OUT/'input.json')
    labels = read(OUT/'labels.json')
    names={(r['key'],r['method']):r['job'] for r in read(OUT/'evidence.json')}
    assert len(names)==len(answers)==len(source)*10
    accounts=defaultdict(Counter)
    scored,parsed,latencies=[],[],[]
    verified=0
    with TemporaryDirectory() as root:
        path=Path(root)/'task.db'
        for item,truth in zip(source,labels,strict=True):
            k=item['id']
            assert truth['id']==k
            def reply(method):
                result=answers[names[k,method]]
                group=method.rstrip('01')
                accounts[group].update(calls=1,input_tokens=result['input_tokens'],
                     output_tokens=result['output_tokens'],caps=int(result['finish']=='length'))
                return result
            def edits(method):
                raw=reply(method)
                text = raw['output'] if raw['finish']=='eos' else ''
                return dl.parse_batch(text,4) if method=='old_format' else sp.decode_fields(text)
            ops={m:edits(m) for m in ('typed_compact','typed_full','old_format')}
            oracle = [dl.edit_code(v) for v in truth['codes']]
            for m,records in ops.items():
                accounts[m].update(correct_edits=sum(a==b for a,b in zip(records,oracle)),
                        invalid_edits=sum(e.op=='invalid' for e in records))
            ops['typed']=oracle
            parsed.append(dict(key=k,edits={name:[asdict(e) for e in records] for name,records in ops.items()}))
            pair_choice=reader(reply('pair_read'),'tasks',2,item['cards'])
            with TaskJournal(path,k) as db:
                db.record_batch(item['events'])
                planner=sp.ScopedPlanner(db)
                for src,tick,view,task,change in updates(item,ops['typed_compact']):
                    assert planner.record(truth['project'],source=src,when=tick,view=view,target=task,effect=change)
            with TaskJournal(path,k) as db:
                planner=sp.ScopedPlanner(db)
                for i,(q,expected) in enumerate(zip(item['queries'],truth['answers'],strict=True)):
                    answer=expected['plan']
                    fields=intent(reply('intent'+str(i)))
                    if fields=={'intent':expected['intent'],'workers':expected['workers']}:
                        accounts['intent']['correct']+=1
                    actual=prepare_query(q,fields)
                    diagnostic=prepare_query(q,expected)
                    picked=reader(reply('read'+str(i)),'task',1,item['cards'])[0]
                    direct=reply('full_plan'+str(i))
                    plans={'direct':parse(direct['output']) if direct['finish']=='eos' else None,
                           'reader_state':from_id(item['events'],actual,picked),
                           'batch_state':from_id(item['events'],actual,pair_choice[i])}
                    reasons={}
                    for m,records in ops.items():
                        proof=sp.recommend(item['events'],updates(item,records),actual or diagnostic)
                        plans[m]=clean(proof.plan) if actual else None
                        reasons[m]=proof.reason
                        plans[m+'_strict']=None if proof.reason=='invalid' else plans[m]
                    # Controls differ by one mechanism, with unchanged parser predictions.
                    for ablate,settings in [('no_expiry',dict(use_windows=False)),('one_region',dict(separate_pages=False))]:
                        proof=sp.recommend(item['events'],updates(item,ops['typed_compact']),actual or diagnostic,**settings)
                        plans[ablate]=clean(proof.plan) if actual else None
                    plain=sp.recommend(item['events'],[],actual or diagnostic)
                    plans['habits_only']=clean(plain.plan) if actual else None
                    oracle_answer=clean(sp.recommend(item['events'],updates(item,oracle),diagnostic).plan)
                    assert exact(oracle_answer,answer)
                    watermark=db.db.total_changes
                    clock=perf_counter()
                    live=planner.suggest(actual or diagnostic)
                    latencies.append(1000*(perf_counter()-clock))
                    assert db.db.total_changes==watermark
                    assert live==sp.recommend(item['events'],updates(item,ops['typed_compact']),actual or diagnostic)
                    verified+=1
                    details={}
                    for m,plan in plans.items():
                        correct=exact(plan,answer)
                        ask=bool(plan and plan.get('action')=='clarify')
                        details[m]=dict(correct=correct,extra=not correct and ask,
                            invalid=plan is None,wrong=not correct and not ask,
                            wrong_task=bool(not ask and plan and plan.get('task')!=answer.get('task')),
                            target_only=bool(plan and plan.get('task') and plan['task']==answer.get('task')),plan=plan)
                    scored.append(dict(key=k,probe=i,scenario=truth['scenario'],pair=truth['pair'],world=truth['world'],
                         domain=truth['project'],answer=answer,readings=fields,reasons=reasons,decisions=details))
    save(OUT/'scored.json',scored)
    save(OUT/'parsed.json',parsed)
    results={}
    for name in ['all','ambiguous','resolvable',*sorted({r['scenario'] for r in scored})]:
        subset=[r for r in scored if name in ('all',r['scenario']) or
                (name in ('ambiguous','resolvable') and (name=='ambiguous')==(r['answer']['action']=='clarify'))]
        summaries,yes={},{}
        for method in scored[0]['decisions']:
            decisions=[r['decisions'][method] for r in subset]
            panel={k:sum(r[k] for r in decisions) for k in ('correct','wrong','extra','invalid','wrong_task','target_only')}
            assert panel['correct']+panel['wrong']+panel['extra']==len(subset)
            yes[method]=[r['correct'] for r in decisions]
            twins=defaultdict(list)
            for r in subset:
                twins[r['pair']].append(r['decisions'][method]['correct'])
            panel.update(both_worlds_both_probes=sum(len(x)==4 and all(x) for x in twins.values()),
                         loss=(5*panel['wrong']+panel['extra'])/len(subset))
            summaries[method]=panel
        results[name]=dict(n=len(subset),stats=summaries)
        if name=='all':
            results[name]['paired_pp']={k:compare(yes['typed_compact'],v,subset) for k,v in yes.items()
                                         if k!='typed_compact'}
        print(name,len(subset),*(summaries[k]['correct'] for k in ('direct','reader_state','typed_compact',
                                                    'typed_full','old_format','typed')))
    path=OUT/'report.json'
    timing = read(path)['sql_ms'] if path.exists() else np.percentile(latencies,[50,95]).tolist()
    receipt(path,dict(done=now(),seconds=perf_counter()-t,code=sha(Path(__file__)),verified_queries=verified,
           sqlite='Close then reopen DB per episode. No task was run. Read path leaves total_changes unchanged.',
           sql_ms=timing,sql_percentiles=[50,95],output=sha(OUT/'scored.json'),results=results,
           cost=read(OUT/'finished.json'),environment=read(OUT/'environment-0.json'),accounts=accounts,
           generation_seconds=elapsed,limitations='typed uses annotated scopes but the same intent parser. '
                  'Invalid writes with a still-active barrier ask. Strict sensitivity scores this as failure. '
                  'All models use first outputs. Quoted history and scenarios were synthesized.'))


if __name__=='__main__':
    assert __debug__
    run()
