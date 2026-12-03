import unittest
from collections import Counter

from associative_memory.fresh_question_trial import normalize, select_questions


class FreshQuestionTrialTests(unittest.TestCase):
    def test_uses_unique_questions_outside_original_sample(self):
        qa = [dict(category=category, question=f'Question {category} item {item}?')
              for category in (1, 2, 3, 4) for item in range(10)]
        previously_used = [0, 10, 20, 30]
        qa.append(dict(category=1, question='QUESTION 1 item 0!'))
        qa.append(dict(category=2, question='question 2 item 3.'))
        selected = select_questions(qa, previously_used)
        self.assertEqual(selected, select_questions(qa, previously_used))
        questions = [normalize(qa[i]['question']) for i in selected]
        self.assertEqual(len(questions), 32)
        self.assertEqual(len(set(questions)), 32)
        self.assertFalse(set(questions) & {normalize(qa[i]['question']) for i in previously_used})
        self.assertEqual(Counter(qa[i]['category'] for i in selected), {1:8, 2:8, 3:8, 4:8})
