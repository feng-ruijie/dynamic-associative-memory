from pathlib import Path
import tempfile
from unittest import TestCase
from associative_memory.memory_path import Use, retrieve
from associative_memory.confirmation import ConfirmationHistory
from associative_memory.context_planner import ContextPlanner
from associative_memory.task_journal import TaskJournal
from associative_memory.session_recall import DAY
from scripts.return_bundle.demo import build
from scripts.return_bundle.paths import make


class TestPath(TestCase):
    def setUp(self):
        self.roles = dict(script=['s','s2'], source=['d','d2'], settings=['m','m2'])
        self.h = [Use(str(i),i*DAY,a,b) for i,(a,b) in enumerate([
            ('desk','s'),('s','d'),('d','m'),('desk','s'),('s','d'),('d','m2')])]

    def test_insufficient_and_tie(self):
        incomplete = retrieve('desk',self.roles,self.h,before=2*DAY)
        self.assertEqual(incomplete.missing,'settings')
        self.assertFalse(incomplete.accepted(0.))
        tie = retrieve('desk',self.roles,self.h,before=7*DAY,rule='count')
        self.assertFalse(tie.accepted(0.))
        self.assertEqual(tie.weight,tie.runner_up)
        self.assertEqual(retrieve('desk',self.roles,self.h,before=5*DAY).items,('s','d','m'))

    def test_removed_and_replayed(self):
        updated = dict(self.roles,source=['d2'])
        outcome = retrieve('desk',updated,self.h,before=9*DAY)
        self.assertEqual(outcome.missing,'source')
        with self.assertRaises(ValueError):
            retrieve('desk',self.roles,self.h+[self.h[-1]],before=9*DAY)

    def test_max_product_keeps_two_paths(self):
        h = [Use(str(i),i,'desk','s' if i<3 else 's2') for i in range(5)]
        h += [Use('s-d',6,'s','d'),Use('s-d2',7,'s','d2'),Use('s2-d',8,'s2','d'),
              Use('d-m',9,'d','m'),Use('d2-m',10,'d2','m')]
        answer = retrieve('desk',self.roles,h,before=12,rule='count')
        self.assertEqual(answer.items,('s2','d','m'))
        self.assertAlmostEqual(answer.weight,.4)
        self.assertAlmostEqual(answer.runner_up,.3)
        self.assertEqual(answer.support[1],('s2-d',))

    def test_holdout_intervention(self):
        for kind in ('steady','two_shifts','retry'):
            a,h,_,t,info,label,_ = make(1583,kind,0)
            b,j,_,s,other,target,_ = make(1583,kind,1)
            self.assertEqual((a,t,info),(b,s,other))
            self.assertEqual(label['script'],target['script'])
            self.assertNotEqual(label['source'],target['source'])
            self.assertEqual([(e.tick,e.destination) for e in h],[(e.tick,e.destination) for e in j])


class TestPlanning(TestCase):
    def test_paired_real_journal_reopened(self):
        with tempfile.TemporaryDirectory() as temp:
            for i in [0,1]:
                events,q=build(i)
                db = Path(temp)/'demo.db'
                with TaskJournal(db,'demo'+str(i)) as j:
                    j.record_batch(events)
                with TaskJournal(db,'demo'+str(i)) as j:
                    agent = ContextPlanner(j)
                    before = j.db.total_changes
                    plan = agent.suggest(q).plan
                    self.assertEqual(plan['task'],('eval','latency')[i])
                    pin = agent.suggest(dict(q,task='eval')).plan
                    self.assertEqual(pin['arguments'],dict(batch=2,model='9B',cohort='dev'))
                    self.assertEqual(agent.suggest(dict(q,active_view=None,context=None)).plan['action'],'clarify')
                    self.assertEqual(j.db.total_changes,before)

    def test_update_order(self):
        tracker = ConfirmationHistory()
        self.assertEqual(tracker.confidence(1,.9),.9)
        tracker.confirm(1,.9,predicted='x',observed='y')
        with self.assertRaises(ValueError):
            tracker.confidence(1,.9)
        self.assertLess(tracker.confidence(2,.9),.9)
        self.assertAlmostEqual(tracker.confidence(2,.6),.6)
        with self.assertRaises(ValueError):
            tracker.confirm(2,.85,predicted='x',observed=None)
