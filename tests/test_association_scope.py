from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from associative_memory.conditional_usage import Trial,ConditionalUsage
from associative_memory.directive_ledger import parse_batch,compile_history,Ledger,edit_code
from associative_memory.scope_memory import Edit,Event,resolve
from associative_memory.task_journal import TaskJournal
from associative_memory.scoped_planner import ScopedPlanner,active_decision,decode_fields
from associative_memory.session_recall import DAY


class TestDurableScope(TestCase):
    def setUp(self):
        self.events=[Event('all',1,'root','a',Edit('set','project')),
                     Event('local',2,'board','b',Edit('set','page')),
                     Event('outside',3,'root','a',Edit('window','project',8)),
                     Event('long',4,'board','c',Edit('window','page',7)),
                     Event('brief',5,'board','a',Edit('window','page',2))]

    def test_overlay_stack_and_expiration(self):
        def pick(t,view='board'):
            return resolve(self.events,'abc',view=view,day=t).target
        self.assertEqual([pick(t) for t in (2,3,4,5,6,7,10,11)],list('abbcaccb'))
        self.assertEqual(pick(6,'other'),'a')
        self.assertEqual(resolve(self.events,'abc',day=8,view='board',explicit='a').target,'a')

    def test_revoke_never_reactivates_obsolete_page(self):
        changes=self.events+[Event('erase',6,'board',None,Edit('clear','page'))]
        for tick in (7,10,12):
            self.assertEqual(resolve(changes,'abc',view='board',day=tick).target,'a')

    def test_unavailable_and_vague(self):
        self.assertEqual(resolve(self.events,'ab',day=9,view='board').reason,'target_unavailable')
        h=self.events+[Event('pending',6,'board',None,Edit('unclear'))]
        self.assertIsNone(resolve(h,'abc',day=7,view='board').target)
        h.append(Event('fix',8,'board','b',Edit('set','page')))
        self.assertEqual(resolve(h,'abc',day=9,view='board').target,'b')

    def test_same_day_calendar_east_of_utc(self):
        tick=16*3600000-60000
        changes=[('d',0,'board','a',Edit('set','project')),
                 ('b',tick,'board','b',Edit('window','page',1))]
        def query(t,offset):
            return active_decision(changes,'ab',t,'board',offset_minutes=offset).target
        self.assertEqual(query(tick,480),'a')
        self.assertEqual(query(tick+1,480),'b')
        self.assertEqual(query(tick+60000,480),'a')
        self.assertEqual(query(tick+60000,0),'b')

    def test_same_day_retries_and_unapproved_cues(self):
        history=[Event(str(k),k,'x','a',Edit('use')) for k in range(5)]
        history += [Event('tmp'+str(k),6,'x','b',Edit('use')) for k in range(55)]
        self.assertEqual(resolve(history,'ab',day=8,view='x').target,'a')
        self.assertIsNone(resolve(history,'ab',day=8,view='other').target)
        with self.assertRaises(ValueError):
            resolve(history+[history[-1]],'ab',day=8,view='x')

    def test_strict_codes(self):
        self.assertEqual(edit_code('G7'),Edit('window','project',7))
        self.assertEqual(edit_code('L'),Edit('set','page'))
        self.assertEqual(edit_code('G0').op,'invalid')
        self.assertEqual(edit_code('G-1').op,'invalid')
        self.assertTrue(all(e.op=='invalid' for e in parse_batch('{"codes":["G"]}',2)))
        self.assertTrue(all(e.op=='invalid' for e in decode_fields('{"a":"L","b":"U","c":"R"}')))
        self.assertEqual([e.op for e in decode_fields('{"b":"N","a":"G","d":"U","c":"L3"}')],
                         ['set','ignore','window','unclear'])
        with self.assertRaises(ValueError):
            Edit('window','project',True)
        with self.assertRaises(ValueError):
            compile_history([dict(text='limit')],[])

    def test_ledger_cannot_make_up_a_target(self):
        history=[dict(id='e',day=1,target=None,view='v',text='unknown')]
        ledger=Ledger.from_batch(history,'{"codes":["G"]}')
        self.assertEqual(ledger.retrieve('ab',day=2,view='v').reason,'invalid')


class TestPersistedPlanner(TestCase):
    def test_prior_receipts_scope_and_no_execution(self):
        with TemporaryDirectory() as root:
            p=Path(root)/'scope.db'
            regs=[dict(project='p',task=k,id=k,kind='register',time=0,tool='eval',
                       config={'model':'4B','workers':8}) for k in 'ab']
            req=dict(project='p',active_view='board',time=2*DAY,intent='repeat',text='再跑')
            with TaskJournal(p,'a') as j:
                j.record_batch(regs)
                agent=ScopedPlanner(j)
                update=dict(source='u',when=DAY,view='board',target='a',effect=Edit('set','page'))
                self.assertTrue(agent.record('p',**update))
                self.assertFalse(agent.record('p',**update))
                with self.assertRaises(ValueError):
                    agent.record('p',**dict(update,target='b'))
                with self.assertRaises(ValueError):
                    agent.record('p',**dict(update,target='never',source='bad'))
                with self.assertRaises(ValueError):
                    agent.record('p',**dict(update,effect=Edit('use'),source='bad2'))
                j.record(dict(project='p',id='f',task='a',kind='run',time=DAY+1,run_id='run',
                              status='failed',error='capacity'))
            with TaskJournal(p,'a') as j:
                agent=ScopedPlanner(j)
                self.assertEqual(agent.suggest(req).plan['action'],'inspect')
                self.assertEqual(agent.suggest(dict(req,task='b')).plan['task'],'b')
                self.assertEqual(agent.suggest(dict(req,time=DAY)).plan['action'],'clarify')
                j.record(dict(project='p',id='r',task='a',kind='repair',time=3*DAY,run_id='run',
                              patch={'workers':2}))
                watermark=j.db.total_changes
                plan=agent.suggest(dict(req,time=4*DAY))
                self.assertEqual(plan.plan['arguments']['workers'],2)
                self.assertEqual(plan.evidence,('edit/u',))
                self.assertEqual(agent.suggest(dict(req,time=4*DAY,intent='inspect_failure')).plan['run_id'],'run')
                self.assertEqual(agent.suggest(dict(req,time=4*DAY,active_view='other')).plan['action'],'clarify')
                self.assertEqual(watermark,j.db.total_changes)
            with TaskJournal(p,'other') as j:
                j.record_batch(regs)
                self.assertEqual(ScopedPlanner(j).suggest(req).plan['action'],'clarify')


class TestTrialFeedback(TestCase):
    def init(self,mode):
        m=ConditionalUsage(mode)
        for day in range(1,6):
            m.observe(key=str(day),day=day,page='p',item='a')
        m.apply(Trial('trial','p','b',6,16))
        for day in range(6,16):
            m.observe(key=str(day),day=day,page='p',item='b')
        return m

    def test_forced_is_not_voluntary(self):
        def pick(mode):
            return self.init(mode).suggest(day=16,page='p',available='ab')
        self.assertEqual(pick('all').item,'b')
        self.assertEqual(pick('quarantine').item,'a')
        self.assertIsNone(pick('ask_once').item)
        self.assertEqual(pick('ask_once').reason,'awaiting_confirmation')

    def test_only_after_choice(self):
        for task in 'ab':
            m=self.init('ask_once')
            prefix=m.suggest(day=16,page='p',available='ab')
            self.assertTrue(m.observe(key='answer',day=16,page='p',item=task))
            self.assertFalse(m.observe(key='answer',day=16,page='p',item=task))
            self.assertEqual(m.suggest(day=16,page='p',available='ab'),prefix)
            next_choice=m.suggest(day=17,page='p',available='ab')
            self.assertEqual(next_choice.item,task)
            self.assertEqual(next_choice.released,10 if task=='b' else 0)

    def test_boundaries_and_unrelated_page(self):
        m=self.init('confirm')
        self.assertEqual(m.suggest(day=7,page='p',available='a').reason,'unavailable')
        self.assertIsNone(m.suggest(day=8,page='q',available='ab').item)
        with self.assertRaises(ValueError):
            m.apply(Trial('wrong','p','a',2,2))
        with self.assertRaises(ValueError):
            m.observe(key='old',day=1,page='p',item='a')
