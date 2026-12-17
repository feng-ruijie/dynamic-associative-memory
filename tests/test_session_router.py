from pathlib import Path
import tempfile
from unittest import TestCase

from associative_memory.session_recall import Visit,SessionRecall,CONTENT,FREQUENCY
from associative_memory.session_router import SessionRouter,SessionMemory,tokenize
from associative_memory.task_journal import TaskJournal
from scripts.session_return import corpus


class TestSessionMemory(TestCase):
    def setUp(self):
        self.h=SessionRecall()
        for visit in [Visit(1,'eval','dashboard',(1,2)),Visit(2,'latency','issue',(3,4)),
                      Visit(3,'latency','issue',(3,5)),Visit(4,'eval','dashboard',(1,6))]:
            self.h.observe(visit)

    def test_distinct_associations_not_frequency(self):
        signal=self.h.features(5,'dashboard',(1,))
        swapped=self.h.features(5,'dashboard',(1,),permutation=[1,0,3,2])
        for key in CONTENT+FREQUENCY:
            for task in signal:
                self.assertEqual(signal[task][key],swapped[task][key])
        self.assertGreater(signal['eval']['cue_mass'],swapped['eval']['cue_mass'])
        self.assertGreater(signal['eval']['word_support'],swapped['eval']['word_support'])

    def test_clock_and_empty(self):
        with self.assertRaises(ValueError):
            self.h.observe(Visit(2,'bad','late',()))
        with self.assertRaises(ValueError):
            self.h.features(4,'issue',(3,))
        self.assertEqual(self.h.features(32*corpus.DAY,'dashboard',(1,)),{})
        self.assertEqual(SessionRouter().rank({}),[])

    def test_identifier_masks_and_cap(self):
        message='@alice 看看 #451 上的问题 https://example.org/test 和 deadbeef'
        self.assertEqual(tokenize(message),corpus.terms(message))
        self.assertNotIn('alice',tokenize(message))
        self.assertNotIn('451',tokenize(message))
        self.assertEqual(len(tokenize('test '*128)),96)

    def test_journal_context_is_private_and_non_executing(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'task.db'
            entries=[
                dict(id='reg',time=1,kind='register',project='team',task='x',tool='measure',config={'size':4}),
                dict(id='other',time=2,kind='register',project='team',task='y',tool='simulate',config={'size':5})]
            prior=dict(visit='v1',when=3,task='x',channel='ticket',text='read test for app')
            with TaskJournal(p,'one') as j:
                j.record_batch(entries)
                agent=SessionMemory(j)
                self.assertTrue(agent.observe('team',**prior))
                self.assertFalse(agent.observe('team',**prior))
                with self.assertRaises(ValueError):
                    agent.observe('team',**dict(prior,task='y'))
                agent.observe('team',visit='v2',when=5,task='y',channel='editor',text='simulate failure')
                self.assertNotIn('simulate failure',str(j.db.execute('SELECT tokens FROM cue_visits').fetchall()))
                with self.assertRaises(ValueError):
                    agent.observe('team',**dict(prior,visit='late'))
            request=dict(project='team',time=6,intent='repeat',text='simulate failure')
            with TaskJournal(p,'one') as j:
                agent=SessionMemory(j)
                watermark=j.db.total_changes
                def propose(**kw):
                    return agent.suggest(dict(request,**kw),channel='editor',minimum_margin=0)
                got=propose()
                self.assertEqual(got.plan['action'],'propose')
                self.assertEqual(got.plan['task'],got.ranking[0][0])
                self.assertEqual(propose(time=5).plan['action'],'clarify')
                self.assertEqual(propose(text='@abc #122').plan['action'],'clarify')
                self.assertEqual(propose(task='x').plan['arguments'],{'size':4})
                self.assertEqual(agent.suggest(request,channel='editor',minimum_margin=1.e6).plan['action'],'clarify')
                self.assertEqual(watermark,j.db.total_changes)
                j.record(dict(id='bad',kind='run',run_id='crash',status='failed',error='memory',project='team',
                              task=got.plan['task'],time=7))
                self.assertEqual(propose(time=8).plan['action'],'inspect')
            with TaskJournal(p,'two') as j:
                j.record_batch(entries)
                agent=SessionMemory(j)
                self.assertEqual(agent.suggest(request,channel='editor',minimum_margin=0).reason,'no_history')
