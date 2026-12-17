from dataclasses import replace
from unittest import TestCase

import numpy as np

from associative_memory.cocitation import CitationEvent
from associative_memory.exposure import ExposureHistory


class Encoder:
    def encode(self, text):
        return np.array([1.,0.]) if text=='topic' else np.array([0.,1.])


class ExposureTests(TestCase):
    def setUp(self):
        self.events=[CitationEvent('ns',str(i),'topic' if i==0 else 'other',ids,())
                     for i,ids in enumerate([('a','b','popular'),('popular','c'),('popular',)])]

    def test_popular_record_does_not_benefit_from_independent_exposure(self):
        history=ExposureHistory(self.events,Encoder(),retention=1)
        excess,raw=history.activate('ns','topic',{'a':.9})
        self.assertEqual(set(raw),{'b','popular'})
        self.assertEqual(set(excess),{'b'})
        self.assertAlmostEqual(raw['b'],.45)
        self.assertAlmostEqual(excess['b'],.30)

    def test_only_other_records_from_matching_events_are_eligible(self):
        history=ExposureHistory(self.events,Encoder())
        for seeds in ({},{'a':0},{'c':1},{'unseen':1}):
            self.assertEqual(history.activate('ns','topic',seeds),({},{}))
        self.assertEqual(history.activate('ns','other',{'a':1}),({},{}))
        self.assertEqual(ExposureHistory([],Encoder()).activate('ns','topic',{}),({},{}))

    def test_exposure_does_not_depend_on_answers(self):
        history=ExposureHistory(self.events,Encoder())
        cited=[replace(e,cited=e.shown) for e in self.events]
        args=('ns','topic',{'a':1})
        self.assertEqual(history.activate(*args),ExposureHistory(cited,Encoder()).activate(*args))
        with self.assertRaises(ValueError):
            history.activate('foreign','topic',{'a':1})
        with self.assertRaises(ValueError):
            ExposureHistory(self.events*2,Encoder())
