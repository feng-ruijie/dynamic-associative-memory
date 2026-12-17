from pathlib import Path
import tempfile
from unittest import TestCase
import numpy as np

from associative_memory import session_context as ctx, session_recall as sr, return_receipts as rr
from associative_memory import context_binding as cb, routine, return_policy as rp
from associative_memory.activity_router import ActivityRouter
from associative_memory.activity_memory import ActivityMemory
from associative_memory.task_journal import TaskJournal
from scripts.return_study.grade import parse,exact
from scripts.return_study.transfer_score import decode
from scripts.return_study.split import assign


class TestContext(TestCase):
    def setUp(self):
        self.visits = [sr.Visit(i*60000+100,t,c,()) for i,(t,c) in enumerate(zip('abaca','xyxyx'))]
        self.rows = [rr.Activity(v.when,v.task,v.channel,v.when+150000) for v in self.visits]
        self.m = ctx.ContextRecall()
        for v in self.visits:
            self.m.observe(v)
        self.tick = 270100

    def test_empty_not_exact(self):
        _,x = self.m.design(self.tick,'x',())
        self.assertTrue(np.all(x[:,ctx.COLUMNS.index('exact')]==0))
        self.assertEqual(x.shape,(3,len(ctx.COLUMNS)))
        with self.assertRaises(ValueError):
            self.m.design(self.visits[-1].when,'x',())

    def test_rewiring(self):
        roster,x = self.m.design(self.tick,'x',('apple',))
        p = [1,2,3,4,0]
        _,y = self.m.design(self.tick,'x',('apple',),permutation=p)
        self.assertTrue(np.array_equal(x[:,ctx.STATIC],y[:,ctx.STATIC]))
        self.assertFalse(np.array_equal(x[:,ctx.DYNAMIC],y[:,ctx.DYNAMIC]))
        first = rr.describe(self.rows,roster,self.tick,'x')
        other = rr.describe(self.rows,roster,self.tick,'x',permutation=p)
        self.assertTrue(np.array_equal(first[:,:len(rr.STATUS)],other[:,:len(rr.STATUS)]))

    def test_receipt_future_hidden(self):
        roster,_ = self.m.visible(self.tick)
        censored = rr.visible(self.rows,self.tick)
        self.assertIsNone(censored[2].end)
        self.assertIsNotNone(censored[1].end)
        for delta in (0,1,100000000):
            changed = [rr.Activity(e.start,e.task,e.channel,self.tick+delta if e.end is None else e.end)
                       for e in censored]
            self.assertTrue(np.array_equal(rr.describe(self.rows,roster,self.tick,'x'),
                                           rr.describe(changed,roster,self.tick,'x')))
        with self.assertRaises(ValueError):
            rr.visible(self.rows,self.rows[-1].start)

    def test_batch_vs_online(self):
        router = ActivityRouter(completion_feed=True)
        visits = list(zip(self.visits,[e.end for e in self.rows]))
        predictions,inputs = [],[]
        for when in (270100,360000,400000):
            out = router.forecast(visits,when,'x',())
            order,x = self.m.design(when,'x',())
            inputs.append(np.column_stack((x,rr.describe(self.rows,order,when,'x'))))
            predictions.extend([dict(out.ranking)[t] for t in order])
        sizes = np.asarray([len(x) for x in inputs])
        raw = rp.raw_predictions(np.vstack(inputs),sizes,router.policy['pack'])
        mass,known = rp.masses(raw,sizes,router.policy['settings'])
        self.assertTrue(np.allclose(mass,predictions))
        self.assertTrue(np.all((known>0)&(known<1)))

    def test_components(self):
        components = assign([('A','one'),('B','one'),('B','two'),('C','three')])
        self.assertEqual(components['A','one'],components['B','two'])
        self.assertNotEqual(components['A','one'][1],components['C','three'][1])


class TestActivityJournal(TestCase):
    def test_scope_cutoff_idempotence_and_explicit_state(self):
        with tempfile.TemporaryDirectory() as root:
            db = Path(root)/'j.db'
            entries = [dict(project='p',task=k,time=1,id=k,kind='register',config={'k':k},tool='prepare')
                       for k in 'ab']
            with TaskJournal(db,'u') as j:
                j.record_batch(entries)
                mem = ActivityMemory(j,completion_feed=True)
                for i,task in enumerate('abba'):
                    entry = dict(when=i+2,visit=str(i),task=task,channel='x',text='private topic' if i else None)
                    self.assertTrue(mem.observe('p',**entry))
                    self.assertFalse(mem.observe('p',**entry))
                self.assertNotIn('private topic',str(j.db.execute('SELECT tokens FROM activity_visits').fetchall()))
                request = dict(project='p',time=7,intent='repeat',text='再来一次')
                a = mem.suggest(request,channel='x')
                self.assertTrue(mem.acknowledge('p',visit='0',received_at=7))
                self.assertFalse(mem.acknowledge('p',visit='0',received_at=7))
                with self.assertRaises(ValueError):
                    mem.acknowledge('p',visit='0',received_at=9)
                with self.assertRaises(ValueError):
                    mem.acknowledge('p',visit='3',received_at=1)
                self.assertEqual(a,mem.suggest(request,channel='x'))
            with TaskJournal(db,'u') as j:
                mem = ActivityMemory(j,completion_feed=True)
                changes = j.db.total_changes
                self.assertEqual(a,mem.suggest(request,channel='x'))
                self.assertEqual(mem.suggest(dict(request,text=''),channel='x').reason,'insufficient_input')
                self.assertEqual(mem.suggest(request,channel='x',threshold=1.).plan['action'],'clarify')
                self.assertEqual(j.db.total_changes,changes)
                j.record(dict(project='p',task='a',time=8,id='i',kind='run',run_id='z',status='failed',error='oops'))
                self.assertEqual(mem.suggest(dict(request,time=9,task='a'),channel='x').plan['action'],'inspect')
                j.record(dict(project='p',task='b',time=10,id='pin',kind='pin_next'))
                self.assertEqual(mem.suggest(dict(request,time=11),channel='x').plan['task'],'b')
            with TaskJournal(db,'other') as j:
                j.record_batch(entries)
                mem = ActivityMemory(j,completion_feed=False)
                self.assertEqual(mem.suggest(request,channel='x').reason,'no_history')
                with self.assertRaises(ValueError):
                    mem.acknowledge('p',visit='0',received_at=9)


class TestBinding(TestCase):
    def setUp(self):
        self.options = dict(prior=1.,drift=.01,threshold=.6)
        self.stream = [dict(time=d*sr.DAY,id=str(d)+'-'+str(i)+str(j),view=str(i),context=str(j),
                            task='ab'[i^j]) for d in range(8) for i in range(2) for j in range(2)]

    def test_intervention(self):
        result = cb.bind('ab',self.stream,'0','0',**self.options)
        other = [dict(r,view='1' if r['view']=='0' else '0') for r in self.stream]
        flipped = cb.bind('ab',other,'0','0',**self.options)
        self.assertEqual((result.task,flipped.task),('a','b'))
        self.assertAlmostEqual(sum(result.masses.values()),1.)
        self.assertAlmostEqual(sum(result.projections.values()),1.)
        for v,c in [('unknown','new'),(None,None),('0',None)]:
            self.assertIsNone(cb.bind('ab',self.stream,v,c,**self.options).task)

    def test_same_day(self):
        trial = cb.bind('ab',self.stream,'1','1',**self.options)
        repeated = cb.bind('ab',self.stream+[dict(self.stream[-1],id='again')]*20,'1','1',**self.options)
        self.assertEqual(trial,repeated)
        with self.assertRaises(ValueError):
            cb.bind('ab',list(reversed(self.stream)),'0','0',**self.options)
        result = routine.infer('ab',[(r['id'],r['task'],r['view'],r['context']) for r in self.stream],('0','0'))
        self.assertAlmostEqual(sum(result.weights.values()),1.)
        self.assertEqual(result.choice(.7),'a')

    def test_strict_outputs(self):
        self.assertIsNone(parse('{"task":"x","task":"y"}'))
        self.assertIsNone(parse('extra {}'))
        self.assertFalse(exact({'x':True},{'x':1}))
        for workers in ('true','0','"3"'):
            body = '{"intent":"repeat","task":null,"workers":'+workers+'}'
            self.assertIsNone(decode(dict(output=body,finish='eos'),['a'],parse_only=True))
        self.assertIsNone(decode(dict(output='{}',finish='length'),['a'],parse_only=False))
