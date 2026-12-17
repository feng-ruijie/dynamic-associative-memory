from unittest import TestCase
from pathlib import Path
from tempfile import TemporaryDirectory
from associative_memory.scope_memory import Edit
from associative_memory.trial_planner import TrialAwarePlanner
from associative_memory.task_journal import TaskJournal
from associative_memory.session_recall import DAY


class TestTrialPlanner(TestCase):
    def setup_state(self,journal):
        agent=TrialAwarePlanner(journal)
        journal.record_batch([dict(project='p',task=k,id=k,time=0,kind='register',tool='eval',
                             config={'suite':k,'batch':4}) for k in 'ab'])
        for day in range(1,12):
            self.visit(journal,day,'a' if day<5 else 'b')
        agent.record('p',source='d',when=5*DAY,view='v',target='b',effect=Edit('window','page',7))
        return agent

    def visit(self,journal,day,task,temporary=False):
        journal.record(dict(project='p',task=task,id='r'+str(day),time=day*DAY+5,kind='run',
                    view='v',status='ok',accepted=True,once=temporary,run_id='ok'+str(day)))

    def request(self,day,**extra):
        return dict(project='p',intent='repeat',time=day*DAY,active_view='v',**extra)

    def test_expiration_and_restore(self):
        with TaskJournal(':memory:','u') as journal:
            agent=self.setup_state(journal)
            self.assertEqual(agent.suggest(self.request(9)).plan['task'],'b')
            at_boundary=agent.inspect(self.request(12))
            self.assertEqual(at_boundary.suggestion.reason,'confirm_after_trial')
            self.assertEqual(len(at_boundary.withheld),7)
            self.assertEqual(at_boundary.waiting,('d',))
            self.assertEqual(agent.inspect(self.request(12),ask_on_expiry=False).suggestion.plan['task'],'a')
            self.visit(journal,12,'b',temporary=True)
            self.assertEqual(agent.suggest(self.request(13)).reason,'confirm_after_trial')
            self.visit(journal,13,'a')
            after=agent.inspect(self.request(14))
            self.assertEqual(after.suggestion.plan['task'],'a')
            self.assertEqual(after.reinstated,())
            self.assertEqual(len(after.withheld),7)
            self.assertEqual(at_boundary,agent.inspect(self.request(12)))

    def test_reinstate_only_on_confirmation(self):
        with TemporaryDirectory() as d:
            db=Path(d)/'test.sqlite'
            with TaskJournal(db,'u') as j:
                agent=self.setup_state(j)
                self.assertEqual(agent.suggest(self.request(12,task='a')).plan['task'],'a')
                self.visit(j,12,'b')
            with TaskJournal(db,'u') as j:
                agent=TrialAwarePlanner(j)
                before=j.db.total_changes
                after=agent.inspect(self.request(13))
                self.assertEqual(after.suggestion.plan['task'],'b')
                self.assertEqual(len(after.reinstated),7)
                self.assertFalse(after.withheld)
                self.assertEqual(j.db.total_changes,before)
                j.record(dict(project='p',task='b',id='failed',time=14*DAY,kind='run',
                              status='failed',error='queue',run_id='failure'))
                self.assertEqual(agent.suggest(self.request(15)).plan['run_id'],'failure')

    def test_ambiguous_and_malformed(self):
        with TaskJournal(':memory:','u') as j:
            agent=self.setup_state(j)
            agent.record('p',source='ambiguous',when=12*DAY,view='v',target=None,effect=Edit('invalid'))
            self.assertEqual(agent.suggest(self.request(13)).plan['action'],'clarify')
            agent.record('p',source='confirmed',when=14*DAY,view='v',target='b',effect=Edit('set','page'))
            self.assertEqual(agent.suggest(self.request(15)).plan['task'],'b')
