import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from associative_memory import adaptive, session_recall as sr
from associative_memory.adaptive_session import AdaptiveSessionMemory, AdaptiveSessionRouter
from associative_memory.task_journal import TaskJournal


class TestAdaptiveAssociation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.router = AdaptiveSessionRouter()

    def setUp(self):
        self.h = sr.SessionRecall()
        for event in [sr.Visit(1, 'eval', 'runs', ('model', 'run')),
                      sr.Visit(60001, 'bench', 'dashboard', ('timing',)),
                      sr.Visit(120001, 'eval', 'runs', ('model', 'run')),
                      sr.Visit(240001, 'bug', 'issue', ('crash', 'model'))]:
            self.h.observe(event)

    def test_weights_respond_to_cues_and_reproduce_ranking(self):
        a = self.router.explain(self.h.features(240002, 'issue', ('crash', 'model')))
        b = self.router.explain(self.h.features(240002, 'runs', ('model', 'run')))
        self.assertGreater(sum(abs(x-y) for (_, x), (_, y) in zip(a.weights, b.weights)), .05)
        for trace in (a, b):
            w = dict(trace.weights)
            self.assertEqual(tuple(w), adaptive.EXPERTS)
            self.assertAlmostEqual(sum(w.values()), 1.)
            by_task = dict(trace.votes)
            self.assertEqual(by_task['bug'][-1], 0.)
            self.assertTrue(np.allclose(np.sum(list(by_task.values()), axis=0), 1.))
            for task, logmass in trace.ranking:
                self.assertAlmostEqual(math.exp(logmass), np.dot(list(w.values()), by_task[task]))

    def test_batch_and_online_share_order_and_score(self):
        cases = [self.h.features(300000, 'runs', ('model',)), self.h.features(sr.DAY, 'none', ('again',))]
        self.h.observe(sr.Visit(400000, 'next', 'runs', ('again',)))
        cases.append(self.h.features(sr.DAY, 'issue', ('crash',)))
        x = np.concatenate([sr.matrix(c) for c in cases])
        scores, w, _ = adaptive.predict(x, list(map(len, cases)), sr.ALL, self.router.forests, self.router.policy)
        pos = 0
        for i, case in enumerate(cases):
            trace = self.router.explain(dict(reversed(list(case.items()))))
            self.assertTrue(np.allclose(w[i], list(dict(trace.weights).values())))
            for name in case:
                self.assertAlmostEqual(scores[pos], math.exp(dict(trace.ranking)[name]))
                pos += 1

    def test_empty_single_and_invalid(self):
        self.assertEqual(self.router.rank({}), [])
        rows = self.h.features(300000, 'none', ())
        self.assertEqual(self.router.rank({'bug': rows['bug']}), [('bug', 0.)])
        rows['bug']['position'] = .5
        with self.assertRaises(ValueError):
            self.router.rank(rows)
        rows['bug']['position'] = 1.
        rows['eval']['age'] = math.nan
        with self.assertRaises(ValueError):
            self.router.rank(rows)

    def test_journal_no_self_training_and_override(self):
        with TemporaryDirectory() as root:
            db = Path(root)/'tasks.db'
            request = dict(project='demo', time=100, text='再帮我跑一轮', intent='repeat')
            with TaskJournal(db, 'actor') as j:
                agent = AdaptiveSessionMemory(j)
                for i, task in enumerate(('eval', 'bench')):
                    j.record(dict(id='reg'+task, time=i+1, kind='register', task=task, project='demo',
                                  tool='measure', config={'batch': i+1}))
                for i, task in enumerate(('eval', 'bench', 'eval')):
                    agent.observe('demo', visit='visit'+str(i), when=10+i, task=task,
                                  channel=task, text='验证模型' if task == 'eval' else '测量吞吐')
            with TaskJournal(db, 'actor') as j:
                agent = AdaptiveSessionMemory(j)
                before = j.db.total_changes
                def suggest(margin=0., **kw):
                    return agent.suggest_with_trace(dict(request, **kw), channel='eval', minimum_margin=margin)
                cautious, trace = suggest(1e6)
                self.assertEqual(cautious.reason, 'uncertain')
                self.assertEqual(cautious.plan['action'], 'clarify')
                self.assertEqual(trace.ranking, cautious.ranking)
                auto, details = suggest()
                self.assertEqual(details, trace)
                self.assertEqual(auto, agent.suggest(request, channel='eval', minimum_margin=0.))
                explicit, skipped = suggest(task='bench')
                self.assertIsNone(skipped)
                self.assertEqual(explicit.plan['arguments'], {'batch': 2})
                self.assertEqual(suggest(text='123')[0].reason, 'insufficient_history')
                self.assertEqual(suggest(time=11)[0].reason, 'insufficient_history')
                self.assertEqual(j.db.total_changes, before)
                j.record(dict(id='bad', kind='run', run_id='broken', status='failed', error='memory',
                              project='demo', task=auto.plan['task'], time=101))
                self.assertEqual(suggest(time=102)[0].plan['action'], 'inspect')
            with TaskJournal(db, 'other') as j:
                j.record_batch([dict(id='reg'+task, time=i+1, kind='register', task=task, project='demo',
                                     tool='measure', config={}) for i, task in enumerate(('eval', 'bench'))])
                plan, trace = AdaptiveSessionMemory(j).suggest_with_trace(request, channel='eval', minimum_margin=0.)
                self.assertIsNone(trace)
                self.assertEqual(plan.reason, 'no_history')
