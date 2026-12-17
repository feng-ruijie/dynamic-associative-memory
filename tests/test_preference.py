from unittest import TestCase
from associative_memory.preference import PreferenceFilter, forecast, propose
from scripts.task_resume_dev import DATA,read


class PreferenceTests(TestCase):
    def test_uniform_prior_normalized_confidence_and_abstention(self):
        f=PreferenceFilter(['a','b','c'])
        self.assertIsNone(f.predict().choose(wrong_cost=5,clarify_cost=1))
        for _ in range(12):
            f.observe('a')
            self.assertAlmostEqual(sum(f.predict().probabilities.values()),1.)
        pred=f.predict()
        self.assertEqual(pred.choose(wrong_cost=5,clarify_cost=1),'a')
        self.assertIsNone(pred.choose(wrong_cost=100,clarify_cost=1))

    def test_changed_routine(self):
        f=PreferenceFilter(['a','b'])
        for _ in range(10):
            f.observe('a')
        for _ in range(4):
            f.observe('b')
        self.assertGreater(f.predict().probabilities['b'],.5)

    def test_unrelated_context_no_information(self):
        c=read(DATA/'events.json')[0]
        result=forecast(c['events'],dict(c['request'],active_view='unknown'))
        self.assertEqual(result.observations,0)
        self.assertIsNone(result.choose(wrong_cost=2,clarify_cost=1))

    def test_explicit_choice_outranks_history(self):
        c=read(DATA/'events.json')[0]
        task=c['events'][1]['task']
        action,pred=propose(c['events'],dict(c['request'],task=task),wrong_cost=8,clarify_cost=1)
        self.assertEqual(action['task'],task)
        self.assertEqual(pred.basis,'explicit')
        action,_=propose(c['events'],dict(c['request'],task='unknown'),wrong_cost=8,clarify_cost=1)
        self.assertEqual(action['action'],'clarify')
