from pathlib import Path
import tempfile
from unittest import TestCase

import numpy as np

from associative_memory import context_binding, episode_change, local_binding, memory_bundle as mb
from associative_memory.trusted_activity import ReliableActivityMemory
from associative_memory.task_journal import TaskJournal
from associative_memory.receipt_trust import TrustHistory
from associative_memory.session_recall import DAY
from scripts.return_bundle.dose import make, invariant
from scripts.return_availability.evidence import outcome_features
from scripts.return_availability.design import delivery


class TestFeedback(TestCase):
    def test_transport_and_missing(self):
        self.assertEqual(delivery(100,'lag15',.3,1),900100)
        self.assertEqual(delivery(100,'batch',.3,1),1800000)
        self.assertIsNone(delivery(100,'lost70',.4,1))
        self.assertIsNone(delivery(100,'failure',.4,12))
        self.assertIsNone(delivery(None,'native',.4,1))

    def test_no_current_or_simultaneous_label(self):
        rows = [dict(user='u',repo='r',tick=t,channel='c',answer=i) for t,i in [(1,0),(2,1),(2,0),(3,0)]]
        sizes = np.full(len(rows),2)
        p = np.tile([.2,.8],len(rows))
        q = np.tile([.8,.2],len(rows))
        z = outcome_features(rows,sizes,p,q)
        rows[1]['answer'] = 0
        y = outcome_features(rows,sizes,p,q)
        self.assertTrue(np.array_equal(y[:3],z[:3]))
        self.assertFalse(np.array_equal(y[3],z[3]))
        self.assertTrue(np.array_equal(y[2],y[1]))

    def test_only_real_feedback_and_private_scope(self):
        with tempfile.TemporaryDirectory() as temp:
            f = Path(temp)/'db'
            with TaskJournal(f,'one') as j:
                j.record_batch([dict(kind='register',time=1,id=k,project='p',task=k,tool='report',config={})
                                for k in 'abc'])
                a = ReliableActivityMemory(j)
                for t,k in enumerate('abca',start=2):
                    a.observe('p',visit='v'+str(t),task=k,channel='edit',when=t,text='历史记录')
                a.acknowledge('p',visit='v3',received_at=7)
                q = dict(project='p',time=10,intent='repeat',text='再测一轮')
                mark = j.db.total_changes
                first,trace = a.suggest_with_trace(q,channel='edit')
                self.assertEqual(a.suggest(q,channel='edit'),first)
                self.assertEqual(mark,j.db.total_changes)
                self.assertTrue(0.<trace.weight<1.)
                with self.assertRaises(ValueError):
                    a.learn(trace,visit='missing',received_at=11)
                a.observe('p',visit='wrong',task='c',when=10,channel='edit',text='different')
                with self.assertRaises(ValueError):
                    a.learn(trace,visit='wrong',received_at=11)
                a.observe('p',visit='verified',task='c',when=10,channel='edit',text=q['text'])
                self.assertTrue(a.learn(trace,visit='verified',received_at=12))
                self.assertFalse(a.learn(trace,visit='verified',received_at=12))
                self.assertEqual(a.suggest(q,channel='edit'),first)
                self.assertEqual(a._history('p',12).signals('edit'),TrustHistory().signals('edit'))
            with TaskJournal(f,'one') as j:
                a = ReliableActivityMemory(j)
                self.assertEqual(a._history('p',13).evidence,1)
                self.assertEqual(a._history('x',13).evidence,0)
            with TaskJournal(f,'two') as j:
                a = ReliableActivityMemory(j)
                self.assertEqual(a._history('p',13).evidence,0)
                with self.assertRaises(ValueError):
                    a.learn(trace,visit='verified',received_at=12)


class TestBindings(TestCase):
    def test_neutral_and_changed(self):
        h,q,t = make(987,0,0)
        other,q2,y = make(987,1,4)
        self.assertEqual(invariant(h),invariant(other))
        self.assertEqual(q,q2)
        self.assertNotEqual(t,y)
        self.assertEqual(episode_change.infer('abc',h,*q).task,None)
        self.assertNotEqual(other[-1]['id'],other[-2]['id'])
        for level in range(5):
            h,q,_ = make(129,0,level)
            a = episode_change.infer('abc',h,*q,noise=0.)
            b = local_binding.bind('abc',h,*q,**mb.settings())
            self.assertTrue(np.allclose(list(a.masses.values()),list(b.masses.values())))
            self.assertAlmostEqual(sum(a.regimes.values()),1.)

    def test_stable_equivalent_and_input_validation(self):
        h,q,_ = make(127,1,3)
        opts = dict(prior=.5,drift=.01,threshold=.55)
        a = context_binding.bind('abc',h,*q,**opts)
        b = local_binding.bind('abc',h,*q,local=0.,**opts)
        self.assertTrue(np.allclose(list(a.masses.values()),list(b.masses.values())))
        with self.assertRaises(ValueError):
            episode_change.infer('abc',h+[h[-1]],*q)
        with self.assertRaises(ValueError):
            episode_change.infer('abc',h,*q,drift=1.,noise=.1)
        self.assertIsNone(episode_change.infer('abc',h,None,None).task)

    def test_distinct_roles_and_no_future_leakage(self):
        ids = dict(script=['a','b'],data=['d','e'],empty=[])
        stream = [mb.Activation(i*DAY+j,str(i)+'-'+str(j),str(j),'t',dict(
                    script='ab'[j],data='ed'[j])) for i in range(10) for j in (0,1)]
        outcome = mb.recall(ids,stream,before=9*DAY,view='0',context='t')
        self.assertEqual(outcome.proposed,{'script':'a','data':'e'})
        self.assertEqual(outcome.missing,('empty',))
        self.assertEqual(outcome,mb.recall(ids,stream[:-2],before=9*DAY,view='0',context='t'))
        with self.assertRaises(ValueError):
            mb.recall(ids,stream+[stream[-1]],before=11*DAY,view='0',context='t')
