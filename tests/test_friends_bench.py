"""Regression tests for preserving the unfiltered replay and read-only testing."""
from itertools import combinations
from types import SimpleNamespace
from unittest import TestCase
from scripts.friends_bench import infer, retrieve, build, report


class FriendsTrialTests(TestCase):
    def test_same_question_different_row_ids_reinforce(self):
        shown=['a','b','c','d','e']
        train=[dict(id=idx,question='Same body?',shown=shown,first_score=score)
               for idx,score in [(1,9),(2,3),(3,9)]]
        cfg=dict(learning_rate=.1,retention=.98,max_weight=1,shuffle_seed=42,shuffle_attempts=5)
        states=retrieve.states(dict(config=cfg,snapshots=[0,1,2,3]),train)
        self.assertEqual(states['0']['usage'],[])
        self.assertEqual(len(states['3']['usage']),len(list(combinations(shown,2))))
        self.assertTrue(all(e['coactivation_count']==3 for e in states['3']['usage']))
        self.assertTrue(all(e['coactivation_count']==2 for e in states['3']['positive']))
        self.assertAlmostEqual(states['3']['positive'][0]['weight'],.1*.98**2+.1)
        self.assertAlmostEqual(states['3']['usage'][0]['weight'],.1*(1+.98+.98**2))
        self.assertEqual(states['3']['frequency']['a'],3)

    def test_query_parser_does_not_collapse_prompts(self):
        rows=[dict(input_prompt=f'Read [Question]. Date {i}.\n[Question] What happened?\n[Answer]') for i in (1,2)]
        self.assertEqual(build.body(rows[0]),build.body(rows[1]))
        self.assertNotEqual(*[retrieve.prompt('same facts',r['input_prompt']) for r in rows])

    def test_retrieval_is_read_only(self):
        scores={'a':1.,'b':.1,'c':.09}
        cfg=SimpleNamespace(beta_usage=.25,max_weight=1)
        base=(scores,['a','b'],['a'],{})
        self.assertEqual(retrieve.rank(base,'static',None,{},cfg)[0],['a','b'])
        graph={'a':[('c',.5)]}
        self.assertEqual(retrieve.rank(base,'usage',graph,{},cfg)[0],['a','c','b'])
        self.assertEqual(retrieve.rank(base,'static',None,{},cfg)[0],['a','b'])
        self.assertEqual(scores['c'],.09)

    def test_dialsim_scoring_no_repair(self):
        self.assertTrue(infer.exact(' Ross. ','ross'))
        self.assertFalse(infer.exact('Ross!','Ross'))
        self.assertTrue(infer.parse(' CORRECT. '))
        self.assertFalse(infer.parse('wrong'))
        self.assertIsNone(infer.parse('The answer is correct.'))

    def test_control_failure_is_visible_and_does_not_overwrite_grades(self):
        values={f'official/{kind}:{i}':{'label':True} for kind in ('match','abstain','unrelated')
                for i in range(16)}
        stats=report.calibration(values,'official')
        self.assertEqual(stats['match']['correct_decision'],16)
        self.assertEqual(stats['abstain']['called_correct'],16)
        self.assertEqual(stats['unrelated']['correct_decision'],0)
        self.assertTrue(all(v['label'] for v in values.values()))

    def test_repeated_dates_are_rows_and_separate_from_body_counts(self):
        rows=[]
        for i in range(3):
            rows.append(dict(test_idx=i,correct=int(i==2),question='first' if i<2 else 'second',
                    body_seen=i<2,verdict='correct' if i==2 else 'wrong',changed_context=False,
                    changed_set=False,answer_changed=False,tokens=4,input_tokens=5,output_tokens=1))
        result=report.summarize(rows,rows)
        self.assertEqual(result['n'],3)
        self.assertEqual(result['seen']['n'],2)
        self.assertEqual(result['novel']['correct'],1)
        self.assertAlmostEqual(result['accuracy'],100/3)
        self.assertEqual(result['equal_question_body_pct'],50)
