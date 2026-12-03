from collections import Counter
from unittest import TestCase

from associative_memory.usage_study import chinese_refusal, rewired
from associative_memory.usage_data import DATA, ORDERS
from associative_memory.cli import read_json


class UsageStudyTests(TestCase):
    def test_literal_chinese_unknown_is_an_abstention(self):
        self.assertTrue(chinese_refusal('未知。'))
        self.assertTrue(chinese_refusal('Unknown'))
        self.assertFalse(chinese_refusal('《未知之旅》'))

    def test_disjoint_edges_are_reassigned_without_changing_degree_or_weight(self):
        edges = [dict(node_lo='a',node_hi='b',weight=0.4), dict(node_lo='c',node_hi='d',weight=0.1)]
        result, audit = rewired(edges, 'test', 20)
        self.assertEqual(audit['changed'],2)
        self.assertEqual(sorted(e['weight'] for e in result),[0.1,0.4])
        self.assertEqual(Counter(x for e in result for x in (e['node_lo'],e['node_hi'])),Counter('abcd'))
        self.assertEqual((result,audit),rewired(edges,'test',20))

    def test_single_triangle_remains_intact(self):
        edges = [dict(node_lo=a,node_hi=b,weight=0.1) for a,b in [('a','b'),('a','c'),('b','c')]]
        result, audit = rewired(edges,'test',20)
        self.assertEqual(result,edges)
        self.assertEqual((audit['changed'],audit['swaps']),(0,0))

    def test_construction_uses_only_interleaved_facts(self):
        corpus = read_json(DATA/'facts.json')['namespaces']
        labels = read_json(DATA/'labels.json')
        self.assertEqual(len(corpus),24)
        self.assertEqual(sum(v['split']=='test' for v in labels.values()),18)
        for case in corpus:
            self.assertEqual(set(case),{'namespace_id','raw_interactions'})
            rows=case['raw_interactions']
            self.assertEqual(len({r['interaction_id'] for r in rows}),10)
            self.assertEqual(rows[1]['interaction_id'],'r04')
            self.assertFalse(any('~' in r['content'] for r in rows))
        self.assertEqual(len(set(ORDERS)),3)
        self.assertTrue(all(sorted(order)==list(range(4)) for order in ORDERS))
