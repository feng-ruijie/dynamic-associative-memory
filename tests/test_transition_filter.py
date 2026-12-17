from unittest import TestCase
from associative_memory.transition_filter import TransitionFilter
from associative_memory.retention import Retention
from scripts.scope_study.noise_run import forecast


class TestTransitionFilter(TestCase):
    def test_posterior_normalized(self):
        f=TransitionFilter(['a','b','c'],[(i,'a') for i in range(1,10)],'b')
        begin=f.forecast(1)
        self.assertAlmostEqual(sum(begin.values()),1.)
        self.assertEqual(begin,f.forecast(1))
        f.confirm(1,observed='b')
        self.assertGreater(f.forecast(2)['b'],begin['b'])
        self.assertAlmostEqual(sum(f.forecast(2).values()),1.)
        with self.assertRaises(ValueError):
            f.confirm(1,observed='a')
        with self.assertRaises(ValueError):
            f.confirm(2,observed='other')
        self.assertIsNone(f.pick(3,ask_cost=0.))

    def test_known_exceptions_do_not_update_twice(self):
        first=TransitionFilter('abc',[(1,'a'),(2,'a')],'b')
        second=TransitionFilter('abc',[(1,'a'),(1,'a'),(2,'a')],'b')
        self.assertEqual(first.forecast(1),second.forecast(1))

    def test_post_trial_explicit_guard(self):
        m=Retention('abc',[(1,'a'),(2,'a')],'b')
        self.assertIsNone(m.suggest(1,minimum=.3).task)
        m.confirm(1,chosen='b')
        self.assertEqual(m.suggest(2,minimum=.3).task,'b')
        with self.assertRaises(ValueError):
            m.suggest(2,minimum=-.1)

    def test_future_choices_cannot_change_current_decision(self):
        case=dict(id=1,tasks=['a','b'],prior=[[1,'a'],[2,'a']],temporary='b',first=3,duration=4,
                  visits=[3,4,5,6],confirmed=['a',None,'a','b'])
        other=dict(case,confirmed=['a',None,'b','a'])
        a=forecast(case,{})['answers']
        b=forecast(other,{})['answers']
        self.assertEqual(a[:3],b[:3])
        self.assertNotEqual(a[-1]['distribution'],b[-1]['distribution'])
