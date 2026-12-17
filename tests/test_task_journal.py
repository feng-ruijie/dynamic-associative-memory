import tempfile
from pathlib import Path
from unittest import TestCase

from associative_memory.task_journal import TaskJournal
from scripts.task_resume_dev import DATA, read


class JournalTests(TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db=Path(tmp.name)/'agent.db'
        self.sample=read(DATA/'events.json')[0]

    def test_paired_histories_survive_restart(self):
        cases=read(DATA/'events.json')
        links=read(DATA/'expected.json')
        # Fixture scope test includes an unrelated fragment from an unregistered
        # project. The journal requires complete project histories for insertion.
        with TaskJournal(self.db,'runner') as journal:
            records=self.sample['events']
            self.assertEqual(journal.record_batch(records),len(records))
            self.assertEqual(journal.record_batch(records),0)
        with TaskJournal(self.db,'other') as other:
            self.assertEqual(other.history(self.sample['request']['project']),[])
            self.assertEqual(other.suggest(self.sample['request']).plan['action'],'clarify')
        with TaskJournal(self.db,'runner') as journal:
            q=self.sample['request']
            s=journal.suggest(q)
            self.assertEqual(s.plan,links[self.sample['case_id']]['expected'])
            self.assertEqual(len(s.cue_events),3)
            self.assertEqual(journal.suggest(dict(q,active_view=None)).plan['action'],'clarify')
            self.assertEqual(journal.suggest(q,policy='adaptive',wrong_cost=10.).plan['action'],'clarify')
            self.assertEqual(journal.suggest(q,policy='adaptive',wrong_cost=2.).plan,s.plan)
            self.assertEqual(journal.history(q['project']),records)

    def test_atomic_and_no_future(self):
        events=self.sample['events']
        q=self.sample['request']
        with TaskJournal(self.db,'runner') as journal:
            with self.assertRaises(ValueError):
                journal.record_batch([events[0],dict(events[0],tool='different')])
            self.assertEqual(journal.history(q['project']),[])
            journal.record_batch(events)
            old=journal.suggest(q)
            journal.record(dict(project=q['project'],time=q['time'],kind='cancel',
                                task=old.plan['task'],id='cancel'))
            self.assertEqual(old,journal.suggest(q))
            self.assertNotEqual(old.plan,journal.suggest(dict(q,time=q['time']+1)).plan)
            with self.assertRaises(ValueError):
                journal.record(dict(events[0],id='too-old'))
            with self.assertRaises(ValueError):
                journal.record(dict(events[0],kind='cancel',task='missing',id='wrong',time=q['time']+2))

    def test_configuration_and_recovery(self):
        keys=read(DATA/'expected.json')
        samples=read(DATA/'events.json')
        for j,case in enumerate(samples):
            q=case['request']
            with TaskJournal(self.db,'agent'+str(j)) as journal:
                journal.record_batch(r for r in case['events'] if r['project']==q['project'])
            with TaskJournal(self.db,'agent'+str(j)) as journal:
                self.assertEqual(journal.suggest(q).plan,keys[case['case_id']]['expected'])
