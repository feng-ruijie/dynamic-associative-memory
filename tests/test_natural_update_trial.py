import unittest

from scripts.natural_update_trial import checked_revision


class UpdateQuoteTests(unittest.TestCase):
    def test_accepts_a_unique_standalone_digit_when_enabled(self):
        answer = '{"old":"two","new":"3"}'
        old = {'text':'I tried two recipes.'}
        new = {'text':'I have tried 3 recipes so far.'}
        self.assertIsNone(checked_revision(answer, old, new))
        self.assertEqual(checked_revision(answer, old, new, allow_single_digit=True), {'old':'two','new':'3'})

    def test_does_not_treat_embedded_or_ambiguous_digits_as_evidence(self):
        answer = '{"old":"two","new":"3"}'
        old = {'text':'I tried two recipes.'}
        for text in ('I tried 30 recipes.', 'It costs 3.5 dollars.', 'I printed 3 recipes and cooked 3.'):
            with self.subTest(text=text):
                self.assertIsNone(checked_revision(answer, old, {'text':text}, allow_single_digit=True))


if __name__ == '__main__':
    unittest.main()
