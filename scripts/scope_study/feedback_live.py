"""Use deployed SQLite planner to reproduce the matched post-trial experiment."""
from pathlib import Path
from time import perf_counter
import numpy as np

from associative_memory import trial_planner as tp
from associative_memory.scope_memory import Edit
from associative_memory.task_journal import TaskJournal
from scripts.return_study.paths import DAY,receipt
from scripts.return_study.grade import read_answers
from .feedback import OUT,sha,read,save,now
from .feedback_score import decode


def application():
    start=perf_counter()
    answers,_=read_answers(OUT)
    jobs={link['key']:link['job'] for link in read(OUT/'evidence.json') if link['method']=='scope'}
    forecast={(r['id'],r['adoption'],r['index']):r for r in read(OUT/'scored.json')}
    latencies=[];records=[]
    for case,label in zip(read(OUT/'input.json'),read(OUT/'labels.json'),strict=True):
        identity=case['id']
        assert identity==label['id']
        parsed=decode(answers[jobs[identity]])
        for adoption in (False,True):
            with TaskJournal(':memory:',identity+str(adoption)) as db:
                db.record_batch([dict(id=key,project='p',time=0,kind='register',task=key,
                                     tool='dry_run',config={'case':key}) for key in case['roster']])
                assistant=tp.TrialAwarePlanner(db)
                if not parsed:
                    edit=Edit('invalid')
                else:
                    scope,days=parsed
                    edit=Edit('window',scope,days) if days else Edit('set',scope)
                assistant.record('p',source='trial',when=case['first']*DAY,view=case['view'],
                                 target=case['target'],effect=edit)
                def run(i,d,v,t):
                    return dict(id=i,time=d*DAY+60000,task=t,project='p',kind='run',run_id=i,status='ok',
                                view=v,accepted=True)
                db.record_batch([run('prior'+str(i),d,v,t) for i,(d,v,t) in enumerate(case['history'])])
                for i,step in enumerate(label['followup']):
                    request=dict(time=step['day']*DAY,project='p',active_view=case['view'],intent='repeat')
                    before=db.db.total_changes
                    t=perf_counter()
                    review=assistant.inspect(request)
                    latencies.append((perf_counter()-t)*1000)
                    assert db.db.total_changes==before
                    suggestion=review.suggestion.plan
                    reference=forecast[identity,adoption,i]
                    actual=suggestion.get('task')
                    assert actual==reference['predictions']['ask_once']['item'],(identity,i,actual,parsed)
                    assert suggestion['action'] in ('propose','clarify')
                    records.append(dict(id=identity,adoption=adoption,index=i,chosen=actual,
                          reason=review.suggestion.reason,withheld=len(review.withheld),
                          reinstated=len(review.reinstated)))
                    # Only after the decision did the client observe this independently sampled action.
                    if step['observed']:
                        db.record(run('feedback'+str(i),step['day'],case['view'],reference['truth']))
    path=OUT/'live.json'
    save(OUT/'sqlite.json',records)
    times=read(path)['latency_ms'] if path.exists() else np.percentile(latencies,[50,95]).tolist()
    receipt(path,dict(done=now(),seconds=perf_counter()-start,n=len(records),match=True,latency_ms=times,
        measurement='median and p95 per SQLite suggestion, no execution',script=sha(Path(__file__)),
        output=sha(OUT/'sqlite.json'),planner=sha(Path(tp.__file__)),calls=0,input_tokens=0,output_tokens=0))
    print(len(records),times)


if __name__=='__main__':
    assert __debug__
    application()
