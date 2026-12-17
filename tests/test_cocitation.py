from dataclasses import replace
from unittest import TestCase

import numpy as np

from associative_memory.cocitation import CitationEvent, CitationHistory, rerank, usage_edges
from associative_memory.config import Config
from scripts.usage_cocitation.pilot import parse
from scripts.usage_cocitation.split import norm, pair


class Vectors:
    def encode(self,text):
        return {'now':np.array([1.,0.]),'similar':np.array([.95,.1]),
                'other':np.array([0.,1.]),'distant':np.array([-.2,.8])}[text]


def event(number,citations=('a','b'),query='similar'):
    return CitationEvent('one',str(number),query,('z','b','a','c'),citations)


class CocitationTests(TestCase):
    def test_pair_requires_distinct_visible_ids(self):
        for ids in [('a','a'),('a','missing')]:
            with self.assertRaises(ValueError):
                event(0,ids)
        self.assertEqual(usage_edges([event(0,('a',)),event(1,())],Config()),[])

    def test_weak_evidence_does_not_create_links(self):
        for answer in ('{"answer":"Unknown","source_ids":["a","b"]}',
                       '{"answer":"y","source_ids":["a","missing"]}',
                       '{"answer":"y","source_ids":["b","b"]}',
                       'plain answer'):
            self.assertEqual(parse(dict(text=answer,finish='eos'),['a','b'])['cited'],[])
        a='{"answer":"ok","source_ids":["b","a"]}'
        self.assertEqual(parse(dict(text=a,finish='length'),['a','b'])['cited'],[])
        self.assertEqual(parse(dict(text=a,finish='eos'),['a','b'])['cited'],['b','a'])

    def test_decay_includes_uncited_turns(self):
        rows=[event(0),event(1,()),event(2,('b','a')),event(3,())]
        edge,=usage_edges(rows,Config())
        self.assertAlmostEqual(edge['weight'],.1921192)
        self.assertEqual(edge['coactivation_count'],2)
        self.assertEqual(usage_edges(rows,Config(),'rank_matched')[0]['node_hi'],'z')
        self.assertEqual(len(usage_edges(rows,Config(),'shown')),6)
        cfg=replace(Config(),max_weight=.13)
        self.assertEqual(usage_edges(rows,cfg)[0]['weight'],.13*.98)

    def test_no_cross_namespace_or_repeated_feedback(self):
        with self.assertRaises(ValueError):
            CitationHistory([event(1),event(1)],Vectors())
        with self.assertRaises(ValueError):
            usage_edges([event(1),replace(event(2),namespace='two')],Config())
        with self.assertRaises(ValueError):
            CitationHistory([event(1)],Vectors()).activate('two','now',{})

    def test_pair_can_only_propagate_from_another_active_endpoint(self):
        hist=CitationHistory([event(1),event(2,(),'other'),event(3,(),'distant')],Vectors())
        d,p,_=hist.activate('one','now',{'a':.81})
        self.assertEqual(set(d),{'a','b'})
        self.assertEqual(set(p),{'b'})
        self.assertAlmostEqual(p['b'],d['b']*.81)
        self.assertEqual(hist.activate('one','now',{'z':1})[1],{})
        self.assertEqual(hist.activate('one','now',{'a':.81})[:2],(d,p))
        self.assertEqual(hist.activate('one','other',{'a':1})[1],{})
        self.assertEqual(CitationHistory([],Vectors()).activate('one','now',{}),({},{},[]))

    def test_single_citation_can_be_retrieved_but_not_paired(self):
        hist=CitationHistory([event(1,('b',)),event(2,(),'other'),event(3,(),'distant')],Vectors())
        d,p,_=hist.activate('one','now',{'b':1})
        self.assertEqual(set(d),{'b'})
        self.assertFalse(p)

    def test_rerank_only_two_challengers_and_no_change_at_zero(self):
        base=[dict(memory_id='a',score=.9),dict(memory_id='b',score=.4)]
        full=dict(a=.9,b=.4,c=.3,d=.2,e=.1)
        boosts=dict(a=1.,c=.9,d=.8,e=.6)
        scores,changes=rerank(base,full,['a','b'],boosts,{},.25)
        self.assertEqual(set(changes),{'c','d'})
        self.assertEqual(scores['a'],.9)
        self.assertNotIn('e',scores)
        self.assertEqual(rerank(base,full,['a'],boosts,{},0),({'a':.9,'b':.4},{}))

    def test_normalized_duplicate_detection(self):
        a,b=norm('  When did Ｊoe play?! '),norm('when DID joe play')
        self.assertEqual(a,b)
        self.assertEqual(pair(a,b),(1.,1.))
