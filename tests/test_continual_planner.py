import tempfile
from pathlib import Path
from unittest import TestCase
from associative_memory.continual_planner import ContinualPlanner
from associative_memory.task_journal import TaskJournal
from associative_memory.session_recall import DAY
from scripts.return_bundle.demo import build


class TestContinual(TestCase):
    def test_corrected_confirmations_only_and_scope(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder)/'memory.db'
            events,q = build()
            with TaskJournal(db,'user') as journal:
                journal.record_batch(events)
                planner = ContinualPlanner(journal,calibrate=True)
                baseline = journal.db.total_changes
                first = planner.suggest(q)
                self.assertEqual(first.plan['task'],'eval')
                self.assertEqual(first.plan['arguments'],{'model':'9B','cohort':'dev','batch':2})
                self.assertEqual(first,planner.suggest(q))
                self.assertEqual(journal.db.total_changes,baseline)
                self.assertEqual(planner.suggest(q,ask_cost=0.).plan['action'],'clarify')
                self.assertEqual(planner.suggest(dict(q,task='latency')).plan['task'],'latency')
                self.assertEqual(planner.suggest(dict(q,active_view=None,context=None)).reason,'missing_context')
                self.assertEqual(planner.suggest(dict(q,intent='inspect_failure')).plan['run_id'],'failure')
                with self.assertRaises(ValueError):
                    planner.confirm(first.ticket,accepted_event='latest')
                trial = dict(project=q['project'],time=q['time']+1,kind='run',task='latency',
                    accepted=True,status='ok',run_id='tmp',id='tmp',once=True,
                    view=q['active_view'],context=q['context'])
                journal.record(trial)
                with self.assertRaises(ValueError):
                    planner.confirm(first.ticket,accepted_event='tmp')
                journal.record(dict(trial,time=trial['time']+1,id='accepted',run_id='job',once=False))
                self.assertTrue(planner.confirm(first.ticket,accepted_event='accepted'))
                self.assertFalse(planner.confirm(first.ticket,accepted_event='accepted'))
                self.assertEqual(first,planner.suggest(q))
            with TaskJournal(db,'user') as journal:
                planner = ContinualPlanner(journal,calibrate=True)
                p = first.ticket.confidence
                self.assertEqual(planner._estimate(q['project'],q['time'],p),p)
                self.assertLess(planner._estimate(q['project'],q['time']+DAY,p),p)
                self.assertEqual(planner._estimate('other',q['time']+DAY,p),p)
            with TaskJournal(db,'other') as journal:
                planner = ContinualPlanner(journal,calibrate=True)
                with self.assertRaises(ValueError):
                    planner.confirm(first.ticket,accepted_event='accepted')

    def test_flipped_workspace(self):
        with TaskJournal(':memory:','user') as journal:
            events,q = build(1)
            journal.record_batch(events)
            planner = ContinualPlanner(journal)
            self.assertEqual(planner.suggest(q).plan['task'],'latency')
            self.assertEqual(planner.suggest(dict(q,intent='inspect_failure')).plan['action'],'clarify')
            self.assertEqual(planner.suggest(dict(q,active_view='new',context='new')).plan['action'],'clarify')
            with self.assertRaises(ValueError):
                planner.suggest(q,wrong_cost=-1.)
