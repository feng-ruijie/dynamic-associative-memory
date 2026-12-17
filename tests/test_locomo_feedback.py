"""Local safeguards for the frozen-history LoCoMo experiment."""
from unittest import TestCase

from scripts import locomo_feedback as run
from scripts.locomo_feedback_score import coverage, contrast


class FeedbackTrialTests(TestCase):
    def test_exact_and_normalized_overlap_or_labels_are_rejected(self):
        groups = [[dict(ns=str(i), index=j, question=f'Which {i} item {j}?') for j in range(size)]
                  for i,size in enumerate((108,36,96))]
        run.verify_groups(groups)
        for update in [dict(ns='0',index=1),dict(question='WHICH 0 ITEM 1.'),dict(answer='leak')]:
            with self.subTest(update=update):
                with self.assertRaises(ValueError):
                    run.verify_groups([*groups[:2],[dict(groups[2][0],**update),*groups[2][1:]]])

    def test_only_full_oracle_can_supply_missing_training_evidence(self):
        e = run.trial.CitationEvent('one','1','Question',('z','a'),('a',))
        seen = run.annotated_event(e,['a','b'],True)
        full = run.annotated_event(e,['a','b'],False)
        self.assertEqual(seen.cited, ('a',))
        self.assertEqual(full.cited, ('a','b'))
        self.assertEqual(e.shown, ('z','a'))
        self.assertEqual(run.annotated_event(e,[],False).cited, ())

    def test_invalid_reference_excluded_as_a_whole(self):
        for raw in [None, ['ok','absent'], 'ok', [], [1]]:
            self.assertEqual(run.evidence_ids(dict(evidence=raw), {'ok'}), [])
        self.assertEqual(run.evidence_ids(dict(evidence=['ok','ok']), {'ok'}), ['ok'])

    def test_source_seen_is_not_the_same_as_pair_reachable(self):
        fit = dict(source_map={'s':'a','t':'b','u':'c','v':'d'},
                   records=[dict(gold=['a','b']),dict(gold=['c']),dict(gold=['x','d'])])
        q = dict(seeds={'a':1}, gold_usage_paths={'b':['a']})
        arms = dict(bare=dict(source_ids=['s']),gold=dict(source_ids=['s','t']))
        flags = coverage(q,fit,{'s','t','u','v'},arms)
        self.assertEqual(set(flags),{'t','u','v'})
        self.assertTrue(all(flags['t'].values()))
        self.assertTrue(flags['u']['history'])
        self.assertFalse(flags['u']['multi'])
        self.assertTrue(flags['v']['multi'])
        self.assertFalse(flags['v']['seed'])

    def test_invalid_questions_count_context_changes_only(self):
        def make(recall, name):
            return dict(hash=name, recall=recall, complete=None if recall is None else int(recall==1))
        rows = [dict(arms={'x':make(a,'x'),'y':make(b,'y')}) for a,b in [(1,0),(.5,1),(None,None)]]
        result = contrast(rows,'x','y')
        self.assertEqual(result['changed'],3)
        self.assertEqual(result['recall'],dict(points=25.,better=1,worse=1,tied=0))
