import unittest
from associative_memory.fixed_reader import repair_upstream_sources


class SourceRepairTests(unittest.TestCase):
    def test_short_utterance_does_not_claim_another_source(self):
        records=[dict(interaction_id='r1',content='Speaker Asays : Thanks.',recorded_at='day1'),
                 dict(interaction_id='r2',content='Speaker Asays : Thanks. I moved to Paris.',recorded_at='day2')]
        context='[source r1,r2] talk start time:day2memory content: Speaker Asays : Thanks. I moved to Paris.memory context: A move'
        repaired,ids,unmatched=repair_upstream_sources(context,records)
        self.assertEqual(ids,['r2']);self.assertEqual(unmatched,0)
        self.assertEqual(repaired.split('] ',1)[1],context.split('] ',1)[1])
        self.assertTrue(repaired.startswith('[source r2]'))

    def test_unresolved_line_cannot_fabricate_provenance(self):
        context='[source invented] a metadata-only continuation'
        repaired,ids,unmatched=repair_upstream_sources(context,[])
        self.assertEqual(ids,[]);self.assertEqual(unmatched,1)
        self.assertNotIn('invented',repaired)

    def test_identical_timestamp_and_content_is_explicitly_ambiguous(self):
        records=[dict(interaction_id=x,content='text',recorded_at='day1') for x in ['a','b']]
        with self.assertRaises(ValueError):
            repair_upstream_sources('[source a,b] talk start time:day1memory content: textmemory context: context',records)


if __name__=='__main__':unittest.main()
