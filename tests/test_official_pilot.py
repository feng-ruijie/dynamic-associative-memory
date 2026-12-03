from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from associative_memory import official_pilot as pilot
from associative_memory.official_pilot_report import paired, compact_ids, author_scorer


class OfficialComparisonTests(unittest.TestCase):
    def test_selection_excludes_previous_questions_and_freezes_every_category(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            files = {name: path / f'{name.lower()}.json' for name in ('SOURCE', 'SYSTEM', 'PREVIOUS')}
            qa = []
            previous = []
            duplicates = set()
            for category in range(1, 6):
                start = len(qa)
                topic = f'Previously used question for category {category}'
                previous.append(dict(query_id=f'q{start:04}', query=topic))
                qa.extend([dict(category=category, question=topic),
                           dict(category=category, question=f' {topic.upper()} ')])
                duplicates.add(start + 1)
                qa.extend(dict(category=category, question=f'New question {category}-{i}') for i in range(10))
            pilot.write_json(files['SOURCE'], [dict(sample_id=pilot.NS, qa=qa)])
            pilot.write_json(files['SYSTEM'], dict(namespaces=[]))
            pilot.write_json(files['PREVIOUS'], dict(namespaces={pilot.NS: previous}))

            with patch.multiple(pilot, **files):
                spec = pilot.fix_protocol(path)
                selected = set(spec['questions'])
                self.assertEqual(len(selected), 40)
                self.assertTrue({f'q{i:04}' for i in selected}.isdisjoint(spec['previous_questions_excluded']))
                self.assertTrue(selected.isdisjoint(duplicates))
                for category in range(1, 6):
                    self.assertEqual(sum(qa[i]['category'] == category for i in selected), 8)
                self.assertEqual(pilot.fix_protocol(path), spec)
                spec['our_memory_budget'] = 9999
                pilot.write_json(path / 'protocol.json', spec)
                with self.assertRaisesRegex(ValueError, 'Protocol'):
                    pilot.fix_protocol(path)

    def test_shared_reader_experiment_pairs_by_question(self):
        rows=[{'category':i,'author':{'f1':0.25},'ours':{'f1':v}} for i,v in enumerate([0.5,0.,0.75,0.25,1.],1)]
        result=paired(rows,'ours',{1,2,3,4})
        self.assertEqual((result['wins'],result['losses'],result['ties']),(2,1,1))
        self.assertAlmostEqual(result['delta_points'],12.5)
        self.assertEqual(compact_ids('[D1:2] a\ncontinued\n[D2:10] b'),['D1:2','D2:10'])

    @unittest.skipUnless((pilot.UPSTREAM/'utils.py').is_file(), 'Optional upstream checkout is absent')
    def test_fixed_author_scorer_separates_trap_and_correct_refusal(self):
        QA,score=author_scorer()
        question=QA(question='Where?',answer=None,evidence=[],category=5,adversarial_answer='Tokyo')
        self.assertEqual(score('Not mentioned in the conversation',question)[1]['adversarial_correct'],1)
        self.assertEqual(score('Tokyo',question)[1]['adversarial_correct'],0)
        self.assertEqual(score('Tokyo',question,True)[1]['f1'],1)
        self.assertEqual(score('Tokyo',question,False)[1]['f1'],0)
        ordinary=QA(question='What?',answer='cats',evidence=[],category=4)
        self.assertEqual(score('cat',ordinary)[1]['f1'],0)


if __name__=='__main__':unittest.main()
