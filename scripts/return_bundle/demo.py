"""A local toy project with confirmed past work. No real log or tool execution."""
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import asdict
import json

from associative_memory.task_journal import TaskJournal
from associative_memory.context_planner import ContextPlanner
from associative_memory.session_recall import DAY


def build(flipped=False):
    project = '记忆实验'
    events = []
    def event(day,kind,task,**kw):
        i = len(events)
        events.append(dict(id=f'e{i}',time=day*DAY+i,kind=kind,task=task,project=project,**kw))
    event(0,'register','eval',tool='run_eval',config=dict(model='4B',cohort='dev',batch=8))
    event(0,'register','latency',tool='bench',config=dict(model='4B',index='candidate',batch=16))
    for day in range(1,11):
        for i in range(2):
            task = ('eval','latency')[i]
            view = ('实验台账','测速页面')[i^flipped]
            event(day,'run',task,view=view,context='周报',run_id=f'log{day}-{i}',status='ok',accepted=True)
    event(11,'set_default','eval',patch={'model':'9B'})
    event(12,'run','eval',view='实验台账',context='周报',once=True,accepted=True,
          override={'model':'27B'},run_id='one-off',status='ok')
    event(13,'run','eval',status='failed',error='内存不足',run_id='failure')
    event(14,'repair','eval',run_id='failure',patch={'batch':2})
    event(14,'run','latency',run_id='latest',status='ok',accepted=False)
    req = dict(project=project,time=21*DAY,intent='repeat',text='再帮我跑一轮。',active_view='实验台账',context='周报')
    return events,req


def example():
    rows = []
    with TemporaryDirectory() as d:
        for i in (0,1):
            events,q = build(i)
            db = Path(d)/'state.db'
            with TaskJournal(db,'sandbox'+str(i)) as journal:
                journal.record_batch(events)
            with TaskJournal(db,'sandbox'+str(i)) as journal:
                agent = ContextPlanner(journal)
                for key,query in [('repeat',q),('explicit',dict(q,task='eval')),
                                  ('missing',dict(q,active_view=None,context=None)),
                                  ('inspect',dict(q,intent='inspect_failure',text='上次为什么失败？'))]:
                    watermark = journal.db.total_changes
                    decision = agent.suggest(query)
                    assert journal.db.total_changes==watermark
                    rows.append(dict(world=i,condition=key,request=query,decision=asdict(decision)))
                    print(i,key,decision.reason,json.dumps(decision.plan,ensure_ascii=False),decision.confidence)
    return rows


if __name__=='__main__':
    example()
