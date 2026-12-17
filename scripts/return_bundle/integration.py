"""Replay bound, non-executing journal proposals on all previously sealed streams."""
from collections import Counter
from itertools import groupby
from pathlib import Path
from time import perf_counter
import gzip,json
import numpy as np

from associative_memory import continual_planner as cp, task_journal
from .longitudinal import LONG
from .fit import RUN,DAY,now,receipt,sha,read,save

OUT = RUN/'integration'
OUT.mkdir(exist_ok=True)


def main():
    t = perf_counter()
    source = read(LONG/'results.json')
    assert source['online']==sha(LONG/'online.json') and source['remote']['output']==sha(LONG/'forecasts.gz')
    assert sha(cp.MODEL)==cp.MODEL_HASH and read(cp.MODEL)==read(LONG/'models.json')['context']
    with gzip.open(LONG/'forecasts.gz','rt') as stream:
        forecasts = {row['id']:row['answers']['context'] for row in map(json.loads,stream)}
    calibrated = {r['key']:r for r in read(LONG/'online.json')['records']}
    with gzip.open(LONG/'prefixes.gz','rt') as stream:
        jobs = {r['id']:r for r in map(json.loads,stream)}
    labels = read(LONG/'labels.json')
    counters = Counter()
    trials,timing = [],[]
    for owner,group in groupby(labels,key=lambda r:r['cluster']):
        sequence = list(group)
        with task_journal.TaskJournal(':memory:',str(owner)) as db:
            a = cp.ContinualPlanner(db)
            b = cp.ContinualPlanner(db,calibrate=True)
            first = jobs[sequence[0]['id']]
            db.record_batch([dict(id=key,time=0,kind='register',task=key,tool='dry_run',config={'tag':key},
                            project='p') for key in first['tasks']])
            history = jobs[sequence[-1]['id']]['history']
            events = [dict(id='e'+str(i),time=d*DAY+i+1,kind='run',project='p',task=task,view=v,context=c,
                           status='ok',accepted=True,run_id='j'+str(i)) for i,(d,task,v,c,_) in enumerate(history)]
            db.record_batch(events[:len(first['history'])])
            for i,role in enumerate(sequence):
                key = role['id']
                query = jobs[key]
                day = query['day']
                assert query['history']==history[:len(query['history'])]
                request = dict(project='p',time=day*DAY,intent='repeat',active_view=query['view'],
                               context=query['context'],text='再来一轮。')
                current = db.db.total_changes
                start = perf_counter()
                fixed = a.suggest(request)
                corrected = b.suggest(request)
                timing.append((perf_counter()-start)*500.)
                assert db.db.total_changes==current
                observed = role['truth']
                assert fixed.plan.get('task')==forecasts[key]['task'],key
                assert all(r.plan['action'] in ('propose','clarify') for r in (fixed,corrected))
                counters['n'] += 1
                counters['without_ticket'] += int(corrected.ticket is None)
                counters['changed_online'] += int(corrected.plan.get('task')!=calibrated[key]['task'])
                used = corrected.plan.get('task')
                counters['correct' if used==observed else 'wrong' if used else 'ask']+=1
                trials.append(dict(key=key,base=fixed.plan,online=corrected.plan,reason=corrected.reason,
                                   confidence=corrected.confidence))
                if i+1<len(sequence):
                    begin = len(query['history'])
                    end = len(jobs[sequence[i+1]['id']]['history'])
                    new = events[begin:end]
                    assert new[0]['task']==observed and new[0]['time']//DAY==day
                    db.record_batch(new)
                    if corrected.ticket is not None:
                        assert b.confirm(corrected.ticket,accepted_event=new[0]['id'])
                        assert not b.confirm(corrected.ticket,accepted_event=new[0]['id'])
        if counters['n']%3000==0:
            print(counters['n'],round(perf_counter()-t,2),flush=True)
    save(OUT/'journal.json',trials)
    path = OUT/'journal.meta.json'
    times = np.percentile(timing,[50,95]).tolist()
    if path.exists():
        times = read(path)['ms_p50_p95']
    receipt(path,dict(done=now(),seconds=perf_counter()-t,ms_p50_p95=times,counters=dict(counters),
        config=cp.MODEL_HASH,code=sha(Path(__file__)),planner=sha(Path(cp.__file__)),
        output=sha(OUT/'journal.json'),source=sha(LONG/'results.json'),llm_calls=0,api_cny=0,
        input_tokens=0,output_tokens=0,tool_calls=0,
        semantics='Simulated journal. The deployed option skips calibration for unseen cues and ties. '
        'The offline diagnostic updated all raw predictions. Timing per decision averages paired calls.'))
    print(counters,times)


if __name__=='__main__':
    assert __debug__
    main()
