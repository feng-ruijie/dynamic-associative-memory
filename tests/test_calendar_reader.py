from unittest import TestCase
from unittest.mock import patch
from associative_memory.calendar_reader import resolve_dates,annotate


class CalendarReaderTests(TestCase):
    def test_granularity_and_cross_year_rollover(self):
        line='[r1] 5:04 pm on 1 January, 2024 | Ali: Last month I reserved a room for next year, two days ago.'
        self.assertEqual(resolve_dates(line),['last month = December 2023','next year = 2025','two days ago = 30 December 2023'])

    def test_vague_expressions_have_no_invented_day(self):
        self.assertEqual(resolve_dates('[r] 2024-03-02 | A: Last week I arrived.'),[])
        self.assertEqual(resolve_dates('[r] missing | A: 去年到了。'),[])
        self.assertEqual(resolve_dates('[r] 2024-03-02 | A: 去年到了。'),['去年 = 2023'])

    def test_annotations_do_not_displace_original_evidence(self):
        text='[r] 2024-03-02 | A: last year.\n[s] 2024-03-02 | B: the reply'
        with patch('associative_memory.calendar_reader.count_tokens',side_effect=lambda v,_:len(v)):
            self.assertEqual(annotate(text,len(text),'test'),text)
            self.assertIn('last year = 2023',annotate(text,len(text)+100,'test'))
